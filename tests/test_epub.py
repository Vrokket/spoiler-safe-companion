"""Each chapter of these small books holds a secret word, to see exactly when it is unlocked."""

import zipfile

import pytest

from spoilersafe import cli
from spoilersafe.book import load_book
from spoilersafe.epub import EpubError, read_epub
from spoilersafe.search import keyword_search

FILLER = "The rain kept falling on the quiet town while the travellers waited for news. " * 3


def page(*parts):
    body = "".join(parts)
    return (
        '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml">'
        f"<head><title>Ignored</title><style>p {{}}</style></head><body>{body}</body></html>"
    )


def text(secret):
    return f"<p>{FILLER}</p><p>Then came {secret}.</p>"


def make_epub(path, pages, toc, title="Test Novel", extra=None):
    """`pages` maps file names to HTML. `toc` lists (title, link) or (title, link, children)."""

    def points(entries):
        return "".join(
            f"<navPoint><navLabel><text>{name}</text></navLabel><content src='{link}'/>"
            f"{points(children[0]) if children else ''}</navPoint>"
            for name, link, *children in entries
        )

    items = "".join(
        f"<item id='p{i}' href='Text/{name}' media-type='application/xhtml+xml'/>"
        for i, name in enumerate(pages)
    )
    spine = "".join(f"<itemref idref='p{i}'/>" for i in range(len(pages)))
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr(
            "META-INF/container.xml",
            "<container xmlns='urn:oasis:names:tc:opendocument:xmlns:container'><rootfiles>"
            "<rootfile full-path='OEBPS/content.opf'/></rootfiles></container>",
        )
        archive.writestr(
            "OEBPS/content.opf",
            "<package xmlns='http://www.idpf.org/2007/opf'>"
            f"<metadata xmlns:dc='http://purl.org/dc/elements/1.1/'><dc:title>{title}</dc:title>"
            "</metadata><manifest><item id='ncx' href='toc.ncx' "
            f"media-type='application/x-dtbncx+xml'/>{items}</manifest>"
            f"<spine toc='ncx'>{spine}</spine></package>",
        )
        archive.writestr(
            "OEBPS/toc.ncx",
            "<ncx xmlns='http://www.daisy.org/z3986/2005/ncx/'><navMap>"
            f"{points(toc)}</navMap></ncx>",
        )
        for name, content in pages.items():
            archive.writestr(f"OEBPS/Text/{name}", content)
        for name, content in (extra or {}).items():
            archive.writestr(name, content)
    return path


@pytest.fixture
def light_novel(tmp_path):
    """The usual mess: front matter, a chapter cut in two files, two chapters in one file."""
    pages = {
        "cover.xhtml": page("<img src='cover.jpg'/>"),
        "legal.xhtml": page(f"<p>All rights reserved. ISBN 978-0. {FILLER}</p>"),
        "contents.xhtml": page("<h1>Contents</h1><p>Prologue, The Betrayal of Kaito</p>", FILLER),
        "prologue.xhtml": page("<h1>Prologue</h1>", text("alpha")),
        "ch1_split_000.xhtml": page("<h1>Chapter 1</h1>", text("bravo")),
        "ch1_split_001.xhtml": page(text("charlie")),
        "both.xhtml": page(
            "<h1 id='c2'>Chapter 2</h1>",
            text("delta"),
            "<h1><a id='c3'></a>Chapter 3</h1>",
            text("echo"),
        ),
        "afterword.xhtml": page("<h1>Afterword</h1>", text("foxtrot")),
    }
    toc = [
        ("Cover", "Text/cover.xhtml"),
        ("Contents", "Text/contents.xhtml"),
        ("Prologue", "Text/prologue.xhtml"),
        ("Chapter 1", "Text/ch1_split_000.xhtml"),
        ("Chapter 2", "Text/both.xhtml#c2"),
        ("Chapter 3", "Text/both.xhtml#c3"),
        ("Afterword", "Text/afterword.xhtml"),
    ]
    return make_epub(tmp_path / "novel.epub", pages, toc)


def unlocked_at(book):
    """For each secret word, the first chapter at which the reader can see it."""
    secrets = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot"]
    seen = {}
    for chapter in book.titles:
        read = " ".join(p.text for p in book.read_so_far(chapter))
        for secret in secrets:
            if secret in read:
                seen.setdefault(secret, chapter)
    return seen


def test_chapters_follow_the_table_of_contents(light_novel):
    book = load_book(light_novel)
    assert book.title == "Test Novel"
    assert list(book.titles.values()) == [
        "Prologue",
        "Chapter 1",
        "Chapter 2",
        "Chapter 3",
        "Afterword",
    ]
    assert unlocked_at(book) == {
        "alpha": 1,
        "bravo": 2,
        "charlie": 2,
        "delta": 3,
        "echo": 4,
        "foxtrot": 5,
    }


def test_front_matter_is_dropped(light_novel):
    everything = " ".join(p.text for p in load_book(light_novel).passages)
    assert "All rights reserved" not in everything
    assert "Betrayal" not in everything  # chapter titles can spoil too
    assert "Ignored" not in everything


def test_broken_link_in_the_contents_never_unlocks_too_early(tmp_path):
    pages = {
        "a.xhtml": page("<h1>One</h1>", text("alpha")),
        "b.xhtml": page("<h1>Two</h1>", text("bravo")),
    }
    toc = [("One", "Text/a.xhtml"), ("Two", "Text/b.xhtml#missing")]
    book = load_book(make_epub(tmp_path / "x.epub", pages, toc))
    assert unlocked_at(book) == {"alpha": 1, "bravo": 2}


def test_chapter_missing_from_the_contents_stays_locked(tmp_path):
    pages = {
        "a.xhtml": page("<h1>One</h1>", text("alpha")),
        "b.xhtml": page("<h1>Two</h1>", text("bravo")),
    }
    book = load_book(make_epub(tmp_path / "x.epub", pages, [("One", "Text/a.xhtml")]))
    assert unlocked_at(book) == {"alpha": 1, "bravo": 2}
    assert book.titles[2] == "Two"


def test_no_contents_gives_one_chapter_per_page(tmp_path):
    pages = {"a.xhtml": page(text("alpha")), "b.xhtml": page("<h2>Two</h2>", text("bravo"))}
    book = load_book(make_epub(tmp_path / "x.epub", pages, []))
    assert unlocked_at(book) == {"alpha": 1, "bravo": 2}
    assert list(book.titles.values()) == ["Part 1", "Two"]


def test_nested_contents_keep_the_parent_title(tmp_path):
    pages = {
        "a.xhtml": page(
            "<h1>Chapter 1</h1><p id='s1'>1</p>", text("alpha"), "<p id='s2'>2</p>", text("bravo")
        )
    }
    toc = [("Chapter 1", "Text/a.xhtml", [("1", "Text/a.xhtml#s1"), ("2", "Text/a.xhtml#s2")])]
    book = load_book(make_epub(tmp_path / "x.epub", pages, toc))
    assert list(book.titles.values()) == ["Chapter 1 > 1", "Chapter 1 > 2"]


def test_series_is_one_long_book_in_the_right_order(tmp_path):
    for volume, secret in ((10, "charlie"), (2, "bravo"), (1, "alpha")):
        pages = {"a.xhtml": page("<h1>Start</h1>", text(secret))}
        make_epub(tmp_path / f"Saga Vol {volume}.epub", pages, [("Start", "Text/a.xhtml")])
    book = load_book(tmp_path)
    assert list(book.titles.values()) == ["Vol. 1: Start", "Vol. 2: Start", "Vol. 3: Start"]
    assert unlocked_at(book) == {"alpha": 1, "bravo": 2, "charlie": 3}


def test_furigana_is_not_mixed_into_the_text(tmp_path):
    word = "<p>The <ruby>saint<rp>(</rp><rt>seijo</rt><rp>)</rp></ruby> smiled.</p>"
    pages = {"a.xhtml": page("<h1>One</h1>", word, text("alpha"))}
    _, chapters = read_epub(make_epub(tmp_path / "x.epub", pages, [("One", "Text/a.xhtml")]))
    assert "The saint smiled." in chapters[0].paragraphs


def test_protected_book_is_refused(tmp_path):
    encryption = (
        "<encryption xmlns:enc='http://www.w3.org/2001/04/xmlenc#'><enc:EncryptedData>"
        "<enc:CipherData><enc:CipherReference URI='OEBPS/Text/a.xhtml'/></enc:CipherData>"
        "</enc:EncryptedData></encryption>"
    )
    pages = {"a.xhtml": page(text("alpha"))}
    extra = {"META-INF/encryption.xml": encryption}
    with pytest.raises(EpubError, match="protected"):
        read_epub(make_epub(tmp_path / "x.epub", pages, [], extra=extra))


def test_bad_files_give_a_clear_error(tmp_path):
    fake = tmp_path / "fake.epub"
    fake.write_text("not a zip")
    with pytest.raises(EpubError, match="not a valid EPUB"):
        read_epub(fake)
    images = make_epub(tmp_path / "manga.epub", {"a.xhtml": page("<img src='1.jpg'/>")}, [])
    with pytest.raises(EpubError, match="only contain images"):
        read_epub(images)


def test_japanese_is_refused_for_now(tmp_path):
    pages = {"a.xhtml": page("<p>" + "吾輩は猫である。 " * 30 + "</p>")}
    with pytest.raises(ValueError, match="Japanese"):
        load_book(make_epub(tmp_path / "x.epub", pages, []))


def test_accents_do_not_matter_in_french(tmp_path):
    pages = {"a.xhtml": page("<h1>Un</h1>", text("Éléa, l’héritière"))}
    book = load_book(make_epub(tmp_path / "x.epub", pages, [("Un", "Text/a.xhtml")]))
    assert "Éléa" in keyword_search(book.passages, "Qui est elea ?")[0].text


def test_command_line_reads_an_epub(light_novel, capsys):
    cli.main(["chapters", "--book", str(light_novel)])
    assert "2  Chapter 1" in capsys.readouterr().out
    cli.main(["search", "Who is echo?", "--book", str(light_novel), "--chapter", "3"])
    assert "echo" not in capsys.readouterr().out
    cli.main(["search", "Who is echo?", "--book", str(light_novel), "--chapter", "4"])
    assert "echo" in capsys.readouterr().out
