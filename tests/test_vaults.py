"""Collections (oracle/vaults.py): folders the user fills, studied ahead of time, used when named."""
import pytest

from oracle import rag, setup, vaults


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "data_dir", lambda: tmp_path)
    monkeypatch.setattr(rag, "_embed", lambda *a, **k: None)  # keywords only (no Ollama here)
    monkeypatch.setattr(vaults, "digest_soon", lambda cid=None: None)  # tests study explicitly
    vaults._progress.clear()
    monkeypatch.setitem(vaults._llm, "llm", None)  # another test may have attached one
    return tmp_path


class FakeLLM:
    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def generate(self, prompt, system="", temperature=0.2, **k):
        self.calls.append((system[:30], prompt[:200]))
        if system is vaults.BRIEF_SYSTEM:
            return "## What this is\nHelldivers 2 lore.\n## Key facts\nSuper Earth fights the Terminids and Automatons."
        if system is vaults.LIKENESS_SYSTEM:
            return "Woman in her thirties, oval face, green eyes, long auburn wavy hair, freckles."
        if system is vaults.VISUAL_SYSTEM:
            return "Yellow-and-black armour, cape, bug-like enemies."
        return "notes: Super Earth, Terminids, Automatons, Liberty, stratagems, Democracy Officer"


def test_names_aliases_and_possessives():
    assert vaults.named("Sarah", ["my wife"], "paint my wife at a gala")
    assert vaults.named("Sarah", ["my wife"], "Sarah's dress in the rain")
    assert vaults.named("Helldivers 2", [], "a stream idea for helldivers tonight")
    assert vaults.named("Helldivers 2", [], "HELLDIVERS 2 song")
    assert not vaults.named("Sarah", ["my wife"], "Sarahville is a town")
    assert not vaults.named("Helldivers 2", [], "a song about divers")


def test_create_rename_delete(home):
    c = vaults.create("Helldivers 2", "HD2, helldivers")
    assert c["id"] == "helldivers-2" and c["aliases"] == ["HD2", "helldivers"]
    with pytest.raises(ValueError):
        vaults.create("helldivers 2")
    c = vaults.update("helldivers-2", name="Helldivers II")
    assert c["id"] == "helldivers-ii" and (home / "collections" / "Helldivers II").is_dir()
    assert vaults.delete("helldivers-ii") and vaults.listing() == []


def test_documents_digest_into_a_brief_and_answer_named_requests(home):
    vaults.create("Helldivers 2", "HD2")
    d = vaults.folder("helldivers-2")
    (d / "lore").mkdir()
    (d / "lore" / "factions.md").write_text("# Factions\nThe Terminids are bugs farmed for E-710 fuel. "
                                            "The Automatons are cyborg robots from the Cyberstan system.\n" * 3)
    (d / "notes.txt").write_text("Stratagem codes: Eagle Airstrike is up, right, down, right. Liberty forever.")
    summary = vaults.summary(d)
    assert summary["documents"] == 2 and summary["status"] == "stale"
    llm = FakeLLM()
    vaults.study(d, llm)
    s = vaults.summary(d)
    assert s["status"] == "ready" and "Terminids" in s["brief"] and "2 documents read" in s["message"]
    q, srcs, note = vaults.with_context("write a song about the Automatons for my HD2 stream")
    assert "Super Earth" in q and "Cyberstan" in q and srcs and srcs[0]["n"] == "C1" and "Helldivers 2" in note
    assert vaults.context("what's the weather like")[0] == ""
    # unchanged files: studying again calls the language model no more
    n = len(llm.calls)
    vaults.study(d, llm)
    assert len(llm.calls) == n


def test_without_a_language_model_documents_are_still_searchable(home):
    vaults.create("Recipes")
    d = vaults.folder("recipes")
    (d / "pasta.txt").write_text("Carbonara: guanciale, pecorino romano, eggs, black pepper. No cream, ever.")
    vaults.study(d, None)
    assert vaults.summary(d)["status"] == "waiting"
    text, srcs, _ = vaults.context("what goes in carbonara from my recipes")
    assert "guanciale" in text


def test_photos_of_a_person_become_a_likeness_and_face_references(home, monkeypatch, tmp_path):
    from oracle.solvers import vision
    vaults.create("Sarah", ["my wife"])
    d = vaults.folder("sarah")
    for i in range(3):
        (d / f"p{i}.jpg").write_bytes(b"\xff\xd8" + bytes([i]) * 100)
    (d / "beach.jpg").write_bytes(b"\xff\xd8beach")
    monkeypatch.setattr(vision.VisionSolver, "describe", lambda self, items, say, ask=None:
                        ("OTHER\nA beach at sunset." if "beach" in items[0]["name"] else
                         "PERSON\nA woman with green eyes and long auburn hair."))
    monkeypatch.setattr(vaults, "_learn_subject", lambda *a, **k: "")
    vaults.study(d, FakeLLM())
    s = vaults.summary(d)
    assert s["person"] and "auburn" in s["likeness"] and s["faces"] == 3 and s["pictures"] == 4
    pic = vaults.for_picture("my wife at a gala event dressed to the nines", {"arch": "sdxl"})
    assert "auburn" in pic["notes"] and len(pic["faces"]) == 3 and pic["said"]
    # a real person's likeness is never used for sexual pictures
    for ok in ("my wife in sexy red lingerie", "my wife in a swimsuit, looking sexy"):
        yes = vaults.for_picture(ok, {"arch": "sdxl"})
        assert yes["faces"] and not yes["blocked"] and "nude" in yes["negative"]
    for bad in ("my wife having sex", "an erotic picture of my wife", "my wife topless"):
        assert "sarah" in vaults.for_picture(bad, {"arch": "sdxl"})["blocked"]
    no = vaults.for_picture("my wife nude on the beach", {"arch": "sdxl"})
    assert not no["notes"] and not no["faces"] and "sarah" in no["blocked"] and "doesn't" in no["said"][0]
    # the likeness reaches chat and writing too
    assert "auburn" in vaults.context("describe Sarah for a birthday poem")[0]


def test_files_are_added_once_and_removed_safely(home, tmp_path):
    vaults.create("Notes")
    src = tmp_path / "up"
    src.mkdir()
    (src / "plan.txt").write_text("the plan")
    out = vaults.add_files("notes", [src / "plan.txt", src / "plan.txt"])
    assert out["added"] == 1 and out["files"] == ["plan.txt"]
    with pytest.raises(ValueError):
        vaults.remove_file("notes", "../../etc/passwd")
    assert vaults.remove_file("notes", "plan.txt")["documents"] == 0


def test_vision_copies_are_not_counted_as_the_users_pictures(home, tmp_path):
    from PIL import Image
    from oracle import attachments
    c = vaults.create("Sarah")
    src = tmp_path / "IMG_1.jpg"
    Image.new("RGB", (64, 48), (200, 100, 50)).save(src)
    vaults.add_files(c["id"], [src])
    d = vaults.folder(c["id"])
    (d / "IMG_0.vision.jpg").write_bytes(b"old")  # left by an older ORACLE: tidied away
    sig = vaults._signature(vaults.files(d))
    attachments.vision_image(d / "IMG_1.jpg")  # studying the picture makes a smaller copy for the vision model
    fs = vaults.files(d)
    assert [p.name for p in fs["pictures"]] == ["IMG_1.jpg"] and not (d / "IMG_0.vision.jpg").exists()
    assert vaults._signature(fs) == sig  # so studying doesn't make the collection look changed
    assert vaults.add_files(c["id"], [src])["pictures"] == 1


def test_a_failed_picture_add_on_is_learned_again_and_its_reason_shown(home, tmp_path, monkeypatch):
    from oracle import imagemodels, subjects, taste_train
    c = vaults.create("Sarah")
    d = vaults.folder(c["id"])
    pics = []
    for i in range(4):
        (d / f"p{i}.jpg").write_bytes(b"x" * (i + 1))
        pics.append(d / f"p{i}.jpg")
    monkeypatch.setattr(imagemodels, "get", lambda _: None)
    monkeypatch.setattr(subjects, "train_arch", lambda m: "sdxl")
    monkeypatch.setattr(taste_train, "capacity", lambda arch: {"ok": True})
    monkeypatch.setattr(subjects, "add_pictures", lambda sid, fs: {})
    started = []
    monkeypatch.setattr(subjects, "start", lambda sid, llm, web=True, arch=None: started.append(sid))
    sid = subjects.slug("col-" + c["id"])
    vaults._set_digest(d, subject=sid, subject_pics=[p.name for p in pics])
    subjects._set(sid, id=sid, name="Sarah", status="training", message="step 40")  # ORACLE was closed mid-way
    sub = vaults.summary(d)["subject"]
    assert sub["status"] == "failed" and "interrupted" in sub["error"]
    vaults._learn_subject(d, "Sarah", pics, None, lambda m: None)  # Study again
    assert started == [sid]
    subjects._set(sid, status="done")
    assert vaults._learn_subject(d, "Sarah", pics, None, lambda m: None) == "picture add-on learned" and started == [sid]
