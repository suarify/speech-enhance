"""Apply the five UI tweaks to client/index.html."""
from pathlib import Path

P = Path(r"C:\workspace\voicefixer\client\index.html")
s = P.read_text(encoding="utf-8")

def sub(old, new, count=1):
    global s
    assert old in s, old[:70]
    s = s.replace(old, new, count)

# 3. reduce the inner left indent by 10% (15% -> 13.5%)
sub(".progress, #filePane, #recordPane, .results, details.diag { margin-left:15%; }",
    ".progress, #filePane, #recordPane, .results, details.diag { margin-left:13.5%; }")

# 4. +10% row spacing inside the box
sub(".progress { margin-top:4px; margin-bottom:23px; }",
    ".progress { margin-top:4px; margin-bottom:25px; }")
sub(".row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-top:4px; margin-bottom:23px; }",
    ".row { display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin-top:4px; margin-bottom:25px; }")
sub(".results { margin-top:30px; padding-top:26px;",
    ".results { margin-top:33px; padding-top:29px;")
sub(".meter { height:7px; background:#f0f0f0; border-radius:999px; overflow:hidden; margin:5px 0 22px; }",
    ".meter { height:7px; background:#f0f0f0; border-radius:999px; overflow:hidden; margin:5px 0 24px; }")
sub("details.diag { margin-top:23px;",
    "details.diag { margin-top:25px;")

# 5. ready indicator is fully opaque
sub(".progress.done { opacity:.3; }",
    ".progress.done { opacity:1; }")

P.write_text(s, encoding="utf-8")
print("css tweaks applied")
