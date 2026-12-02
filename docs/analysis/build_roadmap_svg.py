from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "tongji_stage_report_html" / "assets" / "figures"
DOC_DIR = ROOT / "docs" / "thesis_presentation_assets" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DOC_DIR.mkdir(parents=True, exist_ok=True)


def svg() -> str:
    return r'''<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
  <defs>
    <style>
      .title{font:800 48px Arial, "Noto Sans SC", sans-serif; fill:#0b1f3f}
      .h{font:800 25px Arial, "Noto Sans SC", sans-serif; fill:#0b1f3f}
      .h2{font:800 24px Arial, "Noto Sans SC", sans-serif}
      .txt{font:700 20px Arial, "Noto Sans SC", sans-serif; fill:#0b1f3f}
      .small{font:600 15px Arial, "Noto Sans SC", sans-serif; fill:#0b1f3f}
      .tiny{font:500 13px Arial, "Noto Sans SC", sans-serif; fill:#334155}
      .box{fill:#fff; stroke:#12386b; stroke-width:3}
      .thin{fill:#fff; stroke:#12386b; stroke-width:2}
      .teal{stroke:#0f766e}
      .orange{stroke:#ea580c}
      .dash{stroke-dasharray:9 7}
      .muted{stroke:#94a3b8; stroke-width:2; fill:none}
    </style>
    <marker id="arrow" markerWidth="16" markerHeight="12" refX="15" refY="6" orient="auto">
      <path d="M0,0 L16,6 L0,12 Z" fill="#0b1f3f"/>
    </marker>
    <linearGradient id="road" x1="0" x2="1">
      <stop offset="0" stop-color="#676f72"/>
      <stop offset="1" stop-color="#8b9497"/>
    </linearGradient>
    <g id="car-orange">
      <rect x="-18" y="-8" width="36" height="16" rx="4" fill="#f97316" stroke="#111827" stroke-width="1.5"/>
      <rect x="-9" y="-5" width="13" height="10" rx="2" fill="#fed7aa"/>
      <circle cx="-11" cy="9" r="3" fill="#111827"/><circle cx="12" cy="9" r="3" fill="#111827"/>
    </g>
    <g id="car-blue">
      <rect x="-18" y="-8" width="36" height="16" rx="4" fill="#2563eb" stroke="#111827" stroke-width="1.5"/>
      <rect x="-6" y="-5" width="13" height="10" rx="2" fill="#bfdbfe"/>
      <circle cx="-11" cy="9" r="3" fill="#111827"/><circle cx="12" cy="9" r="3" fill="#111827"/>
    </g>
    <g id="car-teal">
      <rect x="-18" y="-8" width="36" height="16" rx="4" fill="#0f766e" stroke="#111827" stroke-width="1.5"/>
      <rect x="-7" y="-5" width="13" height="10" rx="2" fill="#99f6e4"/>
      <circle cx="-11" cy="9" r="3" fill="#111827"/><circle cx="12" cy="9" r="3" fill="#111827"/>
    </g>
  </defs>

  <rect width="1920" height="1080" fill="#fbfdff"/>
  <text x="960" y="66" text-anchor="middle" class="title">Decoder-Free World Model for Highway Merge</text>

  <!-- Panel 1 -->
  <rect x="24" y="96" width="400" height="590" rx="18" class="box"/>
  <circle cx="68" cy="136" r="28" fill="#12386b"/><text x="68" y="146" text-anchor="middle" font-size="30" font-weight="800" fill="#fff">1</text>
  <text x="126" y="145" class="h">Data Construction</text>
  <g transform="translate(40 178)">
    <rect width="352" height="116" rx="10" class="thin"/>
    <path d="M20 25 H270" stroke="#94a3b8" stroke-width="2" stroke-dasharray="9 9"/>
    <path d="M20 55 H270" stroke="#94a3b8" stroke-width="2" stroke-dasharray="9 9"/>
    <path d="M20 85 H270" stroke="#94a3b8" stroke-width="2" stroke-dasharray="9 9"/>
    <path d="M120 55 C175 45 210 30 275 18" stroke="#0f766e" stroke-width="3" fill="none" stroke-dasharray="7 5"/>
    <path d="M120 55 C170 62 214 84 288 98" stroke="#f97316" stroke-width="3" fill="none"/>
    <use href="#car-orange" x="105" y="55"/><use href="#car-teal" x="62" y="55"/><use href="#car-blue" x="92" y="85"/>
    <text x="218" y="62" class="txt">exiD UAV Tracks</text>
    <text x="302" y="66" font-size="32" fill="#0b1f3f">⌁</text>
  </g>
  <g transform="translate(40 324)">
    <rect width="352" height="116" rx="10" class="thin"/>
    <path d="M18 69 H160 C215 68 245 42 310 27" stroke="#111827" stroke-width="2" fill="none"/>
    <path d="M18 87 H178 C226 86 258 62 326 44" stroke="#111827" stroke-width="2" fill="none" stroke-dasharray="10 8"/>
    <path d="M18 51 H156 C204 51 239 27 300 13" stroke="#111827" stroke-width="2" fill="none" stroke-dasharray="10 8"/>
    <path d="M205 70 L250 50 L255 86 Z" fill="#86a397" stroke="#475569"/>
    <text x="238" y="58" text-anchor="middle" class="txt">Lanelet2 /</text>
    <text x="238" y="84" text-anchor="middle" class="txt">OpenDRIVE</text>
  </g>
  <g transform="translate(40 470)">
    <rect width="352" height="138" rx="10" class="thin"/>
    <rect x="20" y="24" width="156" height="76" fill="url(#road)"/>
    <path d="M20 62 H176" stroke="#fff" stroke-width="2" stroke-dasharray="10 8"/>
    <use href="#car-teal" x="58" y="45"/><use href="#car-orange" x="110" y="63"/><use href="#car-blue" x="62" y="87"/>
    <text x="247" y="61" text-anchor="middle" class="txt">MetaDrive</text>
    <text x="247" y="87" text-anchor="middle" class="txt">BEV Episodes</text>
    <path d="M24 122 H320" stroke="#111827" stroke-width="2" marker-end="url(#arrow)"/>
    <text x="26" y="132" class="tiny">t</text><text x="306" y="132" class="tiny">T</text>
  </g>

  <path d="M440 376 H486" stroke="#0b1f3f" stroke-width="18" marker-end="url(#arrow)"/>

  <!-- Panel 2 -->
  <rect x="496" y="96" width="452" height="590" rx="18" fill="#fff" stroke="#0f766e" stroke-width="3"/>
  <circle cx="544" cy="136" r="28" fill="#0f766e"/><text x="544" y="146" text-anchor="middle" font-size="30" font-weight="800" fill="#fff">2</text>
  <text x="636" y="124" text-anchor="middle" class="h2" fill="#0f766e">Decoder-Free</text>
  <text x="636" y="154" text-anchor="middle" class="h2" fill="#0f766e">World Model</text>
  <g transform="translate(514 178)">
    <rect width="396" height="90" rx="10" fill="#fff" stroke="#0f766e" stroke-width="2"/>
    <polygon points="24,60 82,42 82,66 24,82" fill="#64748b"/><polygon points="36,42 92,26 92,49 36,66" fill="#94a3b8"/>
    <path d="M98 52 H134" stroke="#111827" stroke-width="3" marker-end="url(#arrow)"/>
    <rect x="150" y="28" width="18" height="52" fill="#0f766e"/><rect x="178" y="40" width="18" height="40" fill="#0f766e"/><rect x="206" y="50" width="18" height="30" fill="#0f766e"/><rect x="234" y="61" width="18" height="19" fill="#0f766e"/>
    <text x="300" y="43" class="txt">CNN</text><text x="284" y="69" class="txt">Encoder</text>
  </g>
  <g transform="translate(514 282)">
    <rect width="396" height="82" rx="10" fill="#fff" stroke="#0f766e" stroke-width="2"/>
    <rect x="34" y="19" width="210" height="44" rx="8" fill="#f8fafc" stroke="#111827" stroke-width="2"/>
    <circle cx="62" cy="41" r="9" fill="#fff" stroke="#111827" stroke-width="2"/><circle cx="112" cy="41" r="9" fill="#fff" stroke="#111827" stroke-width="2"/><text x="160" y="47" class="txt">...</text><circle cx="214" cy="41" r="9" fill="#fff" stroke="#111827" stroke-width="2"/>
    <text x="52" y="68" class="tiny">h₁</text><text x="102" y="68" class="tiny">h₂</text><text x="204" y="68" class="tiny">hₜ</text>
    <text x="300" y="36" text-anchor="middle" class="txt">RSSM</text><text x="300" y="62" text-anchor="middle" class="txt">Latent State</text>
  </g>
  <g transform="translate(514 376)">
    <rect width="396" height="82" rx="10" fill="#fff" stroke="#0f766e" stroke-width="2"/>
    <g transform="translate(72 18)">
      <rect width="66" height="50" fill="#fff" stroke="#111827"/>
      <path d="M0 10 H66 M0 20 H66 M0 30 H66 M0 40 H66 M11 0 V50 M22 0 V50 M33 0 V50 M44 0 V50 M55 0 V50" stroke="#94a3b8" stroke-width="1"/>
      <rect x="0" y="0" width="11" height="10" fill="#94a3b8"/><rect x="11" y="10" width="11" height="10" fill="#94a3b8"/><rect x="22" y="20" width="11" height="10" fill="#94a3b8"/><rect x="33" y="30" width="11" height="10" fill="#94a3b8"/><rect x="44" y="40" width="11" height="10" fill="#94a3b8"/>
    </g>
    <path d="M164 42 H220" stroke="#111827" stroke-width="2" marker-end="url(#arrow)"/>
    <text x="306" y="36" text-anchor="middle" class="txt">Barlow</text><text x="306" y="62" text-anchor="middle" class="txt">Off-Diag</text>
  </g>
  <g transform="translate(514 470)">
    <rect width="396" height="82" rx="10" fill="#fff" stroke="#0f766e" stroke-width="2"/>
    <g transform="translate(28 26)">
      <rect x="0" y="18" width="10" height="28" fill="#0f766e"/><rect x="18" y="32" width="10" height="14" fill="#f97316"/><rect x="36" y="22" width="10" height="24" fill="#94a3b8"/><rect x="54" y="14" width="10" height="32" fill="#0f766e"/>
      <rect x="90" y="26" width="10" height="20" fill="#0f766e"/><rect x="108" y="8" width="10" height="38" fill="#94a3b8"/><rect x="126" y="31" width="10" height="15" fill="#f97316"/><rect x="144" y="16" width="10" height="30" fill="#0f766e"/>
    </g>
    <text x="300" y="36" text-anchor="middle" class="txt">SIGReg on</text><text x="300" y="62" text-anchor="middle" class="txt">Deter / Logits</text>
  </g>
  <g transform="translate(514 564)">
    <rect width="396" height="82" rx="10" fill="#fff" stroke="#0f766e" stroke-width="2"/>
    <rect x="20" y="20" width="122" height="44" rx="8" fill="#fff" stroke="#94a3b8"/><circle cx="48" cy="42" r="7" fill="#f97316"/><circle cx="76" cy="42" r="7" fill="#0f766e"/><circle cx="104" cy="42" r="7" fill="#2563eb"/><text x="80" y="18" text-anchor="middle" class="tiny">Phase Head</text>
    <rect x="160" y="20" width="122" height="44" rx="8" fill="#fff" stroke="#94a3b8"/><path d="M174 50 C202 28 228 56 270 32" stroke="#0f766e" stroke-width="2" fill="none"/><path d="M174 58 C202 38 228 64 270 42" stroke="#f97316" stroke-width="2" fill="none" stroke-dasharray="5 4"/><text x="222" y="18" text-anchor="middle" class="tiny">Traj Head</text>
    <text x="340" y="37" text-anchor="middle" class="txt">Phase /</text><text x="340" y="63" text-anchor="middle" class="txt">Traj Heads</text>
  </g>

  <path d="M966 376 H1010" stroke="#0b1f3f" stroke-width="18" marker-end="url(#arrow)"/>

  <!-- Panel 3 -->
  <rect x="1020" y="96" width="468" height="590" rx="18" fill="#fff" stroke="#ea580c" stroke-width="3"/>
  <circle cx="1070" cy="136" r="28" fill="#ea580c"/><text x="1070" y="146" text-anchor="middle" font-size="30" font-weight="800" fill="#fff">3</text>
  <text x="1260" y="124" text-anchor="middle" class="h2" fill="#ea580c">Online Policy</text><text x="1260" y="154" text-anchor="middle" class="h2" fill="#ea580c">Learning</text>
  <g transform="translate(1038 178)"><rect width="432" height="90" rx="10" fill="#fff" stroke="#ea580c" stroke-width="2"/><ellipse cx="84" cy="28" rx="44" ry="13" fill="#fff" stroke="#111827" stroke-width="2"/><path d="M40 28 V66 C40 84 128 84 128 66 V28" fill="none" stroke="#111827" stroke-width="2"/><ellipse cx="84" cy="66" rx="44" ry="13" fill="#fff" stroke="#111827" stroke-width="2"/><text x="256" y="40" text-anchor="middle" class="txt">GT Buffer</text><text x="256" y="66" text-anchor="middle" class="txt">Init</text></g>
  <g transform="translate(1038 282)"><rect width="432" height="90" rx="10" fill="#fff" stroke="#ea580c" stroke-width="2"/><path d="M42 50 C90 6 158 90 232 44" class="muted" stroke-dasharray="8 7"/><circle cx="72" cy="36" r="6" fill="#f97316"/><circle cx="95" cy="56" r="6" fill="#f97316"/><circle cx="130" cy="26" r="6" fill="#0f766e"/><circle cx="150" cy="68" r="6" fill="#2563eb"/><circle cx="192" cy="42" r="6" fill="#94a3b8"/><text x="312" y="38" text-anchor="middle" class="txt">Trajectory</text><text x="312" y="64" text-anchor="middle" class="txt">Manifold Prior</text></g>
  <g transform="translate(1038 386)"><rect width="432" height="90" rx="10" fill="#fff" stroke="#ea580c" stroke-width="2"/><rect x="28" y="26" width="150" height="42" rx="6" fill="#e5e7eb"/><path d="M42 56 H166" stroke="#fff" stroke-width="2" stroke-dasharray="10 8"/><path d="M74 54 C100 44 116 38 154 32" stroke="#111827" stroke-width="1.5" fill="none"/><use href="#car-blue" x="55" y="54" transform="scale(.7)"/><use href="#car-orange" x="132" y="42" transform="scale(.7)"/><text x="102" y="23" font-size="28" fill="#16a34a" font-weight="900">✓</text><text x="102" y="82" font-size="28" fill="#dc2626" font-weight="900">×</text><text x="312" y="32" text-anchor="middle" class="txt">Phase-</text><text x="312" y="58" text-anchor="middle" class="txt">Conditioned</text><text x="312" y="84" text-anchor="middle" class="txt">Action Reward</text></g>
  <g transform="translate(1038 510)"><rect width="432" height="132" rx="10" fill="#fff" stroke="#ea580c" stroke-width="2" stroke-dasharray="10 7"/><path d="M134 70 C182 26 250 26 298 70 C250 114 182 114 134 70" fill="none" stroke="#94a3b8" stroke-width="2" stroke-dasharray="8 7"/><rect x="38" y="46" width="82" height="52" rx="8" fill="#e0f2fe" stroke="#12386b"/><text x="79" y="68" text-anchor="middle" class="small">Actor</text><text x="79" y="88" text-anchor="middle" class="small">(π)</text><rect x="310" y="46" width="82" height="52" rx="8" fill="#e0f2fe" stroke="#12386b"/><text x="351" y="68" text-anchor="middle" class="small">Critic</text><text x="351" y="88" text-anchor="middle" class="small">(V)</text><text x="216" y="64" text-anchor="middle" class="small">Imagination</text><text x="216" y="84" text-anchor="middle" class="small">(World Model)</text><path d="M120 66 C168 30 260 30 310 66" stroke="#111827" fill="none" marker-end="url(#arrow)"/><path d="M310 82 C260 118 168 118 120 82" stroke="#111827" fill="none" marker-end="url(#arrow)"/></g>

  <path d="M1506 376 H1555" stroke="#0b1f3f" stroke-width="18" marker-end="url(#arrow)"/>

  <!-- Panel 4 -->
  <rect x="1562" y="96" width="334" height="590" rx="18" class="box"/>
  <circle cx="1610" cy="136" r="28" fill="#12386b"/><text x="1610" y="146" text-anchor="middle" font-size="30" font-weight="800" fill="#fff">4</text>
  <text x="1750" y="124" text-anchor="middle" class="h">Closed-Loop</text><text x="1750" y="154" text-anchor="middle" class="h">Evaluation</text>
  <g transform="translate(1580 178)"><rect width="296" height="90" rx="10" class="thin"/><text x="26" y="42" class="txt">Merge</text><text x="26" y="68" class="txt">Success</text><rect x="170" y="64" width="20" height="2" fill="#0f766e"/><rect x="214" y="64" width="20" height="2" fill="#0f766e"/><text x="168" y="82" class="tiny">0%</text><text x="212" y="82" class="tiny">0%</text></g>
  <g transform="translate(1580 282)"><rect width="296" height="90" rx="10" class="thin"/><text x="28" y="54" class="txt">Collision</text><rect x="170" y="56" width="20" height="18" fill="#f97316" stroke="#111827"/><rect x="214" y="57" width="20" height="17" fill="#f97316" stroke="#111827"/><text x="165" y="84" class="tiny">21%</text><text x="207" y="84" class="tiny">20.5%</text></g>
  <g transform="translate(1580 386)"><rect width="296" height="90" rx="10" class="thin"/><text x="28" y="54" class="txt">Survival</text><rect x="170" y="18" width="20" height="56" fill="#2563eb" stroke="#111827"/><rect x="214" y="18" width="20" height="56" fill="#2563eb" stroke="#111827"/><text x="165" y="84" class="tiny">79%</text><text x="207" y="84" class="tiny">79.5%</text></g>
  <g transform="translate(1580 490)"><rect width="296" height="138" rx="10" class="thin"/><text x="26" y="34" class="txt">BEV Video</text><rect x="28" y="56" width="242" height="58" fill="#111827"/><image href="expH_ep460_frame_08s.png" x="38" y="64" width="46" height="46"/><image href="gt_loc6_rec79_frame_08s.png" x="94" y="64" width="46" height="46"/><image href="expH_ep460_frame_08s.png" x="150" y="64" width="46" height="46"/><text x="214" y="94" font-size="26" fill="#fff">...</text></g>

  <!-- Evidence band -->
  <rect x="24" y="710" width="1872" height="330" rx="18" fill="#fff" stroke="#12386b" stroke-width="3" stroke-dasharray="11 7"/>
  <rect x="38" y="732" width="112" height="38" rx="7" fill="#12386b"/><text x="94" y="758" text-anchor="middle" fill="#fff" font-size="18" font-weight="700">Evidence</text>
  <g transform="translate(170 748)"><rect width="630" height="252" rx="8" fill="#f8fafc" stroke="#d8e3ea"/><text x="315" y="34" text-anchor="middle" class="h">Training Curves</text><image href="df_traj_vc_ablation_clean.png" x="24" y="52" width="582" height="178"/></g>
  <g transform="translate(830 748)"><rect width="430" height="252" rx="8" fill="#fff" stroke="#d8e3ea"/><text x="215" y="34" text-anchor="middle" class="h">Closed-Loop Metrics</text><rect x="36" y="62" width="358" height="36" fill="#edf5f9" stroke="#cbd5e1"/><text x="50" y="86" class="small">Setting</text><text x="176" y="86" class="small">Merge↑</text><text x="260" y="86" class="small">Coll.↓</text><text x="330" y="86" class="small">Surv.↑</text><g class="small"><text x="50" y="124">P3 imag.</text><text x="190" y="124">0.0</text><text x="274" y="124">21.0</text><text x="342" y="124">79.0</text><text x="50" y="164">P4 eval.</text><text x="190" y="164">0.0</text><text x="274" y="164">20.5</text><text x="342" y="164">79.5</text><text x="50" y="204">Online</text><text x="188" y="204">case</text><text x="270" y="204">video</text><text x="342" y="204">case</text></g><path d="M36 138 H394 M36 178 H394" stroke="#cbd5e1"/></g>
  <g transform="translate(1290 748)"><rect width="560" height="252" rx="8" fill="#f8fafc" stroke="#d8e3ea"/><text x="280" y="34" text-anchor="middle" class="h">GT vs ExpH Video</text><text x="28" y="108" class="txt">GT</text><text x="28" y="190" class="txt">ExpH</text><image href="gt_loc6_rec79_frame_08s.png" x="88" y="70" width="66" height="66"/><image href="gt_loc6_rec79_frame_08s.png" x="168" y="70" width="66" height="66"/><image href="gt_loc6_rec79_frame_08s.png" x="248" y="70" width="66" height="66"/><image href="gt_loc6_rec79_frame_08s.png" x="328" y="70" width="66" height="66"/><text x="418" y="112" class="txt">...</text><image href="expH_ep460_frame_08s.png" x="88" y="152" width="66" height="66"/><image href="expH_ep460_frame_08s.png" x="168" y="152" width="66" height="66"/><image href="expH_ep460_frame_08s.png" x="248" y="152" width="66" height="66"/><image href="expH_ep460_frame_08s.png" x="328" y="152" width="66" height="66"/><text x="418" y="194" class="txt">...</text></g>
</svg>'''


def main() -> None:
    out = OUT_DIR / "technical_roadmap_rebuilt.svg"
    out.write_text(svg(), encoding="utf-8")
    (DOC_DIR / "technical_roadmap_rebuilt.svg").write_text(svg(), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
