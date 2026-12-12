"""Header: hide the text toggle, add a small cloud icon inside the panel."""
from pathlib import Path
import re

P = Path(r"C:\workspace\voicefixer\client\index.html")
s = P.read_text(encoding="utf-8")

start = s.index('<div class="headright">')
end = s.index('</header>')
header_block = s[start:end]

new_header = (
    '  <div class="headright">\n'
    '    <div class="status" id="status"><span class="dot"></span><span id="statusText">LOADING MODEL</span></div>\n'
    '  </div>\n'
)
s = s[:start] + new_header + s[end:]

# Hidden mode buttons keep the existing logic working.
hidden_modes = (
    '  <div class="mode-sink" aria-hidden="true">\n'
    '    <button id="modeOffline" aria-pressed="true">Offline</button>\n'
    '    <button id="modeCloud" aria-pressed="false">Cloud</button>\n'
    '  </div>\n'
)

# Cloud toggle icon in the top right of the panel.
icon = (
    '    <button class="cloudfab" id="cloudToggle" aria-pressed="false" title="Cloud mode" aria-label="Toggle cloud mode">\n'
    '      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">\n'
    '        <path d="M7 18h10a4 4 0 0 0 .5-7.97A6 6 0 0 0 6.2 9.2 4.4 4.4 0 0 0 7 18z"></path>\n'
    '        <path class="slash" d="M3 3l18 18"></path>\n'
    '      </svg>\n'
    '    </button>\n'
)

marker = '  <section class="panel">\n'
s = s.replace(marker, marker + hidden_modes + icon, 1)

css = (
    "  .mode-sink { position:absolute; width:1px; height:1px; overflow:hidden; clip:rect(0 0 0 0); }\n"
    "  .cloudfab { position:absolute; top:12px; right:12px; width:38px; height:38px; border-radius:50%;\n"
    "    border:1px solid var(--line); background:#fff; color:var(--mute); display:grid; place-items:center;\n"
    "    cursor:pointer; z-index:4; transition:color .18s ease, border-color .18s ease, background .18s ease; }\n"
    "  .cloudfab svg { width:19px; height:19px; }\n"
    "  .cloudfab:hover { border-color:var(--ink); color:var(--ink); }\n"
    "  .cloudfab[aria-pressed=\"true\"] { background:var(--ink); color:#fff; border-color:var(--ink); }\n"
    "  .cloudfab[aria-pressed=\"true\"] .slash { display:none; }\n"
    "  .panel { position:relative; }\n"
)
s = s.replace("  .panel { border:1px solid var(--ink); border-radius:16px; padding:22px; }",
              "  .panel { border:1px solid var(--ink); border-radius:16px; padding:22px; }\n" + css, 1)

P.write_text(s, encoding="utf-8")
print("header cleaned, cloud icon added:", 'cloudToggle' in s, 'mode-sink' in s)
