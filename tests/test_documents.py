import zipfile

from oracle import attachments as a


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for k, v in files.items():
            z.writestr(k, v)
    return path


def test_xlsx(tmp_path):
    p = _zip(tmp_path / "b.xlsx", {
        "xl/workbook.xml": '<workbook><sheets><sheet name="Budget" sheetId="1"/></sheets></workbook>',
        "xl/sharedStrings.xml": "<sst><si><t>Rent</t></si><si><t>Cost</t></si></sst>",
        "xl/worksheets/sheet1.xml": '<worksheet><sheetData><row r="1"><c r="A1" t="s"><v>1</v></c></row>'
                                    '<row r="2"><c r="A2" t="s"><v>0</v></c><c r="C2"><v>1200</v></c></row>'
                                    '</sheetData></worksheet>'})
    t = a.text_of(p)
    assert "[sheet: Budget]" in t and "Cost" in t and "Rent\t\t1200" in t


def test_pptx_and_odt(tmp_path):
    p = _zip(tmp_path / "s.pptx", {"ppt/slides/slide2.xml": "<p:sld><a:p><a:t>Second</a:t></a:p></p:sld>",
                                    "ppt/slides/slide1.xml": "<p:sld><a:p><a:t>First</a:t></a:p></p:sld>"})
    t = a.text_of(p)
    assert t.index("First") < t.index("Second") and "[slide 2]" in t
    o = _zip(tmp_path / "d.odt", {"content.xml": "<office><text:p>Hello &amp; welcome</text:p></office>"})
    assert a.text_of(o) == "Hello & welcome"


def test_eml_and_unknown_text(tmp_path):
    e = tmp_path / "m.eml"
    e.write_text("From: x@y.z\nSubject: Lunch\nContent-Type: text/html\n\n<p>Meet <b>at noon</b></p>")
    t = a.text_of(e)
    assert "Subject: Lunch" in t and "Meet at noon" in t
    w = tmp_path / "settings.conf2"
    w.write_text("a=1\n")
    assert a.looks_like_text(w)
    b = tmp_path / "blob.bin"
    b.write_bytes(bytes(range(256)))
    assert not a.looks_like_text(b)


def test_zip_reads_inside(tmp_path):
    p = _zip(tmp_path / "x.zip", {"notes/readme.md": "# Hi there", "../evil.txt": "no", "img.png": "x"})
    t = a.text_of(p)
    assert "# Hi there" in t and "img.png" in t and "--- ../evil.txt" not in t


def test_relevant_parts_finds_the_passage():
    paras = [f"Paragraph {i} about gardening and soil and weather." for i in range(2000)]
    paras[1500] = "The warranty lasts 36 months from purchase."
    text = "Introduction.\n\n" + "\n\n".join(paras)
    out = a.relevant_parts(text, "how long is the warranty?", 6000)
    assert "warranty lasts 36 months" in out and out.startswith("Introduction") and len(out) < 8000
    assert "[… skipped …]" in out
