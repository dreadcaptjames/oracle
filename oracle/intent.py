"""Shared intent checks for the media makers (music, pictures, video, graphics, designs).

Their own patterns spot a verb and a medium ("create ... songs", "make ... image"). That also matches requests
for *words about* the medium: a list of songs to learn, a prompt for an image generator, ideas for a video,
a caption for a picture. Those are text answers. `wants_text_about` catches them so the makers stay out.
"""
from __future__ import annotations

import re

# the user wants something written (a list, a prompt, ideas, names, a description...) rather than the thing itself
_TEXT_THING = (r"(list|lists|prompts?|ideas?|suggestions?|recommendations?|examples?|names?|titles?|captions?|descriptions?|"
               r"descriptors?|keywords?|tags|hashtags|outline|summary|review|critique|breakdown|analysis|explanation|"
               r"tips|advice|guide|tutorial|lesson plan|setlist|set list|playlist|tracklist|track list|chord chart|tabs?|"
               r"lyrics only|script|storyboard|shot list|rundown|ranking|comparison)")
_ABOUT = re.compile(
    rf"\b(create|make|write|give me|generate|produce|put together|compile|draft|come up with|suggest|recommend|craft|build)\b"
    rf"(\s+\w+){{0,3}}?\s+{_TEXT_THING}\b\s*(of|for|about|to|with|that|i can|describing|on)?\b", re.I)
# "songs that are good to teach ... with", "pictures that would suit ..." : asking to pick existing ones
_PICK = re.compile(r"\b(songs|tracks|tunes|albums|artists|bands|movies|films|shows|paintings by|artworks)\s+"
                   r"(that|which|who)\s+(are|is|would|will|could|can|might|work|go|fit|suit|use|teach|help)\b", re.I)
_ASK = re.compile(r"^\s*(what|which|who|how|why|where|when|is|are|can you (tell|explain|recommend|suggest|list|name)|"
                  r"could you (tell|explain|recommend|suggest|list|name)|do you know|recommend|suggest|list|name)\b", re.I)
# a prompt/description *for* a generator or model is always words
_FOR_TOOL = re.compile(r"\b(prompts?|description|caption|alt text)\b.{0,40}\b(for|to use (in|with)|to give)\b.{0,40}"
                       r"\b(generator|midjourney|stable diffusion|sdxl|dall-?e|flux|sora|runway|suno|udio|model|ai|"
                       r"image gen\w*|art gen\w*|video gen\w*|music gen\w*)\b", re.I)
# but these really are asking ORACLE to make the media
_MAKE_ANYWAY = re.compile(r"\b(then|and)\s+(make|generate|create|draw|paint|render|play|use it|run it)\b|"
                          r"\buse (that|this|the) prompt\b", re.I)


def wants_text_about(question: str) -> bool:
    q = (question or "").strip()
    if not q or _MAKE_ANYWAY.search(q):
        return False
    return bool(_FOR_TOOL.search(q) or _ABOUT.search(q) or _PICK.search(q) or _ASK.search(q))
