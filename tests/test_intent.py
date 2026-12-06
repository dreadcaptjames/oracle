import pytest
from oracle.solvers.music import wants_music
from oracle.solvers.image import wants_image
from oracle.solvers.video import wants_video
from oracle.graphics import wants_graphic
from oracle.solvers.design import wants_design

MAKERS = [wants_music, wants_image, wants_video, wants_graphic, wants_design]

TEXT = ["create a list of songs that are good to teach my son power chords with",
        "create a prompt for an image generator of a dragon over a city",
        "write me a prompt for Midjourney: a cozy cabin", "give me 5 ideas for a youtube video about fishing",
        "make a playlist for a road trip", "recommend some songs for a wedding", "what songs use power chords",
        "suggest names for my band", "come up with a caption for my beach photo", "create an image prompt for a sunset",
        "write a video script about coffee"]
MAKE = [("make a song about the sea", wants_music), ("compose a lofi beat", wants_music),
        ("create an image of a dragon over a city", wants_image), ("draw a cat", wants_image),
        ("make a video of waves", wants_video), ("make a thumbnail that says HELLO", wants_graphic),
        ("create a poster with the title 'Summer Fest'", wants_graphic),
        ("design a landing page for a bakery", wants_design),
        ("create a prompt for an image of a dragon and then generate it", wants_image),
        ("make a picture that is bright and happy", wants_image)]


@pytest.mark.parametrize("q", TEXT)
def test_words_about_media_are_answered_in_words(q):
    assert not any(f(q) for f in MAKERS)


@pytest.mark.parametrize("q,f", MAKE)
def test_real_media_requests_still_make_media(q, f):
    assert f(q)
