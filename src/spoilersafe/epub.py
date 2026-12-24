"""Read the chapters of an EPUB, in the order they are read.

An EPUB is a zip of web pages. Three files matter besides the pages themselves:

- ``META-INF/container.xml`` says where the package file is
- the package file (``.opf``) gives the title and the reading order, called the spine
- the table of contents (``nav`` in EPUB 3, ``.ncx`` in EPUB 2) says where each chapter starts

Pages and chapters do not line up: a chapter can be cut into several files, and one file can
hold several chapters. So the text is read as one long stream, cut where the table of contents
points. When the contents are wrong or incomplete, the cut is made earlier rather than later, so
that a mistake hides text for too long instead of showing it too soon.
"""

import posixpath
import re
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urldefrag
from xml.etree import ElementTree

# Pages that are not part of the story. The author's afterword is kept: it often spoils, so it
# has to stay locked until it is reached.
NOT_STORY = re.compile(
    r"(front |back )?cover( page)?|title ?page|half ?title( page)?|insert|(colou?r )?"
    r"(illustrations?|inserts?|gallery)|copyrights?( page| notice| information)?|colophon|imprint|"
    r"uncopyright|(the |brief |table of )?contents( page)?|toc|landmarks|"
    r"(yen )?newsletters?|"
    r"about the (author|publisher|illustrator)s?|(also|other (books|works|titles)) by .*|"
    r"couverture|page de titre|table des mati[eè]res|sommaire|mentions l[eé]gales|"
    r"du m[eê]me auteur",
    re.I,
)
BLOCKS = frozenset(
    "address article aside blockquote body dd div dl dt figcaption figure footer h1 h2 h3 h4 h5 h6 "
    "header hr li main nav ol p pre section table td th tr ul".split()
)
SKIPPED = frozenset("head script style rt rp svg math".split())  # rt and rp: furigana
VOID = frozenset("area base br col embed hr img input link meta source track wbr".split())

LEGAL_NOTICE = re.compile(r"all rights reserved|tous droits réservés|\bISBN\b", re.I)

MIN_WORDS = 20  # shorter than this is a heading page, not a chapter


class EpubError(ValueError):
    """The file cannot be read as an EPUB."""


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return sum(len(paragraph.split()) for paragraph in self.paragraphs)


@dataclass(frozen=True)
class TocEntry:
    title: str
    page: str
    anchor: str


def read_epub(path: str | Path) -> tuple[str, list[Section]]:
    """Return the title of the book and its chapters."""
    try:
        with zipfile.ZipFile(path) as archive:
            package_path = find_package(archive)
            package = ElementTree.fromstring(archive.read(package_path))
            title, pages, toc_path = read_package(package, posixpath.dirname(package_path))
            refuse_encrypted(archive, pages)
            toc = read_toc(archive, toc_path) if toc_path else []
            sections = cut_into_sections(archive, pages, toc)
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as error:
        raise EpubError(f"{path} is not a valid EPUB ({error})") from error
    chapters = keep_story(sections)
    if not chapters:
        raise EpubError(f"no text found in {path}, it may only contain images")
    return title or Path(path).stem, chapters


def find_package(archive: zipfile.ZipFile) -> str:
    container = ElementTree.fromstring(archive.read("META-INF/container.xml"))
    rootfile = container.find(".//{*}rootfile")
    if rootfile is None:
        raise EpubError("no package file listed in META-INF/container.xml")
    return rootfile.attrib["full-path"]


def read_package(package: ElementTree.Element, folder: str) -> tuple[str, list[str], str | None]:
    """Return the title, the pages in reading order, and the path of the table of contents."""
    title = package.findtext(".//{http://purl.org/dc/elements/1.1/}title") or ""
    items = {item.attrib["id"]: item.attrib for item in package.iterfind(".//{*}manifest/{*}item")}
    spine = package.find(".//{*}spine")
    if spine is None:
        raise EpubError("no reading order in the package file")
    pages = [
        resolve(folder, items[ref.attrib["idref"]]["href"])
        for ref in spine.iterfind("{*}itemref")
        if ref.attrib["idref"] in items and ref.get("linear") != "no"
    ]
    toc = next((i for i in items.values() if "nav" in i.get("properties", "").split()), None)
    toc = toc or items.get(spine.get("toc", ""))
    toc = toc or next(
        (i for i in items.values() if i.get("media-type") == "application/x-dtbncx+xml"), None
    )
    return " ".join(title.split()), pages, resolve(folder, toc["href"]) if toc else None


def resolve(folder: str, href: str) -> str:
    return posixpath.normpath(posixpath.join(folder, unquote(href)))


def refuse_encrypted(archive: zipfile.ZipFile, pages: list[str]) -> None:
    """Encrypted fonts are common and harmless. Encrypted pages mean the book is protected."""
    if "META-INF/encryption.xml" not in archive.namelist():
        return
    encryption = ElementTree.fromstring(archive.read("META-INF/encryption.xml"))
    encrypted = {
        posixpath.normpath(unquote(reference.get("URI", "")))
        for reference in encryption.iterfind(".//{*}CipherReference")
    }
    if encrypted & set(pages):
        raise EpubError("this EPUB is protected (DRM), so its text cannot be read")


# ---------------------------------------------------------------- table of contents


def read_toc(archive: zipfile.ZipFile, path: str) -> list[TocEntry]:
    source = decode(archive.read(path))
    folder = posixpath.dirname(path)
    if path.lower().endswith(".ncx"):
        links = ncx_links(ElementTree.fromstring(archive.read(path)))
    else:
        parser = NavParser()
        parser.feed(source)
        links = parser.links
    entries = []
    for title, href in links:
        page, anchor = urldefrag(href)
        entries.append(TocEntry(title, resolve(folder, page) if page else path, unquote(anchor)))
    return entries


def ncx_links(ncx: ElementTree.Element) -> list[tuple[str, str]]:
    links: list[tuple[str, str]] = []

    def visit(node: ElementTree.Element, parents: tuple[str, ...]) -> None:
        for point in node.iterfind("{*}navPoint"):
            label = " ".join((point.findtext("{*}navLabel/{*}text") or "").split())
            content = point.find("{*}content")
            titles = (*parents, label)
            if content is not None:
                links.append((" > ".join(titles), content.get("src", "")))
            visit(point, titles)

    nav_map = ncx.find("{*}navMap")
    if nav_map is not None:
        visit(nav_map, ())
    return links


class NavParser(HTMLParser):
    """Collect the links of ``<nav epub:type="toc">``, with their parents in the title."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self.in_toc = False
        self.parents: list[str] = []  # one title per open <ol>
        self.label: list[str] | None = None
        self.last_label = ""
        self.href: str | None = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "nav":
            kind = attributes.get("epub:type") or attributes.get("role") or "toc"
            self.in_toc = "toc" in kind and not self.links
        elif self.in_toc and tag == "ol":
            self.parents.append(self.last_label)
            self.last_label = ""
        elif self.in_toc and tag in ("a", "span") and self.label is None:
            self.label, self.href = [], attributes.get("href")
            self.label_tag = tag

    def handle_endtag(self, tag):
        if tag == "nav":
            self.in_toc = False
        elif self.in_toc and tag == "ol" and self.parents:
            self.parents.pop()
        elif self.label is not None and tag == self.label_tag:
            self.last_label = " ".join("".join(self.label).split())
            if self.href:
                titles = [title for title in (*self.parents, self.last_label) if title]
                self.links.append((" > ".join(titles), self.href))
            self.label = None

    def handle_data(self, data):
        if self.label is not None:
            self.label.append(data)


# ---------------------------------------------------------------- text


class PageParser(HTMLParser):
    """Turn one page into paragraphs, starting a new section at each anchor of the contents.

    `listed` is false when the contents do not mention the page. If such a page opens with a
    heading, it starts a new section too: it is probably a chapter someone forgot to list.
    """

    def __init__(self, anchors: dict[str, str], sections: list[Section], listed: bool) -> None:
        super().__init__()
        self.anchors = anchors
        self.sections = sections
        self.may_open_section = not listed
        self.text: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag, attrs):
        if tag in SKIPPED or self.skipping:
            self.skipping += tag not in VOID
            return
        if tag in BLOCKS:
            self.flush()
        attributes = dict(attrs)
        anchor = attributes.get("id") or (attributes.get("name") if tag == "a" else None)
        if anchor in self.anchors:
            self.flush()
            self.sections.append(Section(self.anchors.pop(anchor)))
        if tag == "br":
            self.text.append(" ")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.skipping:
            self.skipping -= tag not in VOID
        elif tag in BLOCKS:
            self.flush(heading=tag in ("h1", "h2", "h3"))

    def handle_data(self, data):
        if not self.skipping:
            self.text.append(data)

    def flush(self, heading: bool = False) -> None:
        paragraph = " ".join("".join(self.text).replace("\u2060", "").split())
        self.text = []
        if not paragraph:
            return
        if heading and self.may_open_section:
            self.sections.append(Section(paragraph))
        self.may_open_section = False
        self.sections[-1].paragraphs.append(paragraph)


def cut_into_sections(
    archive: zipfile.ZipFile, pages: list[str], toc: list[TocEntry]
) -> list[Section]:
    sections = [Section("")]
    has_toc = any(entry.page in pages for entry in toc)
    for page in pages:
        source = decode(archive.read(page))
        here = [entry for entry in toc if entry.page == page]
        anchors: dict[str, str] = {}
        for entry in here:
            if entry.anchor and re.search(rf"""["']{re.escape(entry.anchor)}["']""", source):
                anchors.setdefault(entry.anchor, entry.title)
            else:  # the whole page, or an anchor that does not exist
                sections.append(Section(entry.title))
        if not has_toc:  # one section per page, named after its heading if it has one
            sections.append(Section(""))
        parser = PageParser(anchors, sections, listed=bool(here))
        parser.feed(source)
        parser.close()
        parser.flush()
    return sections


def decode(data: bytes) -> str:
    declared = re.search(rb"""encoding=["']([\w-]+)["']""", data[:200])
    encoding = declared.group(1).decode() if declared else "utf-8-sig"
    if encoding.lower() == "utf-8":
        encoding = "utf-8-sig"
    try:
        return data.decode(encoding)
    except (LookupError, UnicodeDecodeError):
        return data.decode("utf-8", errors="replace")


def keep_story(sections: list[Section]) -> list[Section]:
    """Drop covers, copyright pages and the like, and join heading pages to what follows.

    Joining forwards is the safe direction: the text stays locked longer, never shorter.
    """
    chapters: list[Section] = []
    waiting: Section | None = None
    for section in sections:
        if not section.paragraphs or NOT_STORY.fullmatch(section.title.split(" > ")[-1]):
            continue
        if not section.title and LEGAL_NOTICE.search(" ".join(section.paragraphs)):
            continue
        if waiting:
            title = section.title or waiting.title
            section = Section(title, waiting.paragraphs + section.paragraphs)
            waiting = None
        if section.words < MIN_WORDS:
            waiting = section
        else:
            chapters.append(section)
    if waiting and waiting.words and chapters:
        chapters.append(waiting)
    return [
        Section(chapter.title or f"Part {number}", chapter.paragraphs)
        for number, chapter in enumerate(chapters, start=1)
    ]
