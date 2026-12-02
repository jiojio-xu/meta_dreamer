const fs = require("node:fs/promises");
const path = require("node:path");
const { Presentation, PresentationFile } = require("@oai/artifact-tool");

const ROOT = "/Users/jiojio/metadrive";
const OUT_DIR = path.join(ROOT, "outputs");
const PREVIEW_DIR = path.join(OUT_DIR, "stage_report_preview");
const PPTX = path.join(OUT_DIR, "thesis_stage_report.pptx");
const ASSET = path.join(ROOT, "docs/thesis_presentation_assets");
const FIG = path.join(ASSET, "figures");
const CURVES = path.join(FIG, "real_curves");
const VIDEO_FRAMES = path.join(FIG, "video_frames");

const W = 1280;
const H = 720;
const C = {
  bg: "slate-50",
  ink: "slate-950",
  muted: "slate-600",
  line: "slate-200",
  blue: "blue-600",
  blueLight: "blue-50",
  teal: "teal-600",
  tealLight: "teal-50",
  amber: "amber-500",
  amberLight: "amber-50",
  purple: "violet-600",
  purpleLight: "violet-50",
  green: "emerald-600",
  greenLight: "emerald-50",
  red: "red-600",
  redLight: "red-50",
};

function pos(left, top, width, height) {
  return { left, top, width, height };
}

async function writeBlob(file, blob) {
  await fs.writeFile(file, new Uint8Array(await blob.arrayBuffer()));
}

function addText(slide, text, p, style = {}) {
  const box = slide.shapes.add({
    geometry: "textbox",
    position: p,
    fill: "none",
    line: { style: "solid", fill: "none", width: 0 },
  });
  box.text = text;
  box.text.style = {
    fontFace: style.fontFace || "Aptos",
    fontSize: style.fontSize || 20,
    bold: !!style.bold,
    color: style.color || C.ink,
    ...style,
  };
  return box;
}

function addTitle(slide, title, kicker = "") {
  if (kicker) {
    addText(slide, kicker.toUpperCase(), pos(58, 34, 560, 24), {
      fontSize: 11,
      bold: true,
      color: "slate-500",
    });
  }
  addText(slide, title, pos(56, 58, 980, 54), {
    fontSize: 34,
    bold: true,
    color: C.ink,
  });
}

function addFooter(slide, text = "Stage report | Model-Based RL for Highway On-Ramp Merge") {
  addText(slide, text, pos(56, 682, 980, 20), {
    fontSize: 10,
    color: "slate-400",
  });
}

function addCard(slide, p, fill = "white", line = C.line) {
  return slide.shapes.add({
    geometry: "roundRect",
    position: p,
    fill,
    line: { style: "solid", fill: line, width: 1 },
    borderRadius: "rounded-xl",
  });
}

function addImage(slide, relOrAbs, p, fit = "contain", alt = "") {
  const file = path.isAbsolute(relOrAbs) ? relOrAbs : path.join(ROOT, relOrAbs);
  const ext = path.extname(file).toLowerCase();
  const mime = ext === ".jpg" || ext === ".jpeg" ? "image/jpeg" : ext === ".svg" ? "image/svg+xml" : "image/png";
  const data = require("node:fs").readFileSync(file).toString("base64");
  return slide.images.add({ dataUrl: `data:${mime};base64,${data}`, position: p, fit, alt });
}

function bulletList(slide, items, p, opts = {}) {
  const lineH = opts.lineH || 34;
  items.forEach((item, i) => {
    slide.shapes.add({
      geometry: "ellipse",
      position: pos(p.left, p.top + i * lineH + 8, 8, 8),
      fill: opts.dot || C.teal,
      line: { style: "solid", fill: "none", width: 0 },
    });
    addText(slide, item, pos(p.left + 18, p.top + i * lineH, p.width - 18, lineH), {
      fontSize: opts.fontSize || 18,
      color: opts.color || C.ink,
    });
  });
}

function metricCard(slide, x, y, number, label, fill = C.blueLight, color = C.blue) {
  addCard(slide, pos(x, y, 170, 105), fill, "slate-200");
  addText(slide, number, pos(x + 18, y + 18, 134, 42), { fontSize: 36, bold: true, color });
  addText(slide, label, pos(x + 18, y + 66, 134, 28), { fontSize: 14, color: "slate-600" });
}

function arrow(slide, from, to, color = "slate-500") {
  const line = slide.shapes.add({
    geometry: "connector",
    position: { left: from.x, top: from.y, width: to.x - from.x, height: to.y - from.y },
    line: { style: "solid", fill: color, width: 2 },
  });
  return line;
}

function pipelineNode(slide, x, y, w, h, title, sub, fill) {
  addCard(slide, pos(x, y, w, h), fill);
  addText(slide, title, pos(x + 18, y + 15, w - 36, 24), { fontSize: 17, bold: true });
  addText(slide, sub, pos(x + 18, y + 45, w - 36, h - 50), { fontSize: 13, color: "slate-600" });
}

async function main() {
  await fs.mkdir(OUT_DIR, { recursive: true });
  await fs.mkdir(PREVIEW_DIR, { recursive: true });

  const deck = Presentation.create({ slideSize: { width: W, height: H } });

  // 1 Cover
  {
    const s = deck.slides.add();
    s.background.fill = C.bg;
    addText(s, "阶段性汇报", pos(58, 46, 240, 28), { fontSize: 14, bold: true, color: C.teal });
    addText(s, "基于有模型强化学习的高速公路匝道汇入决策研究", pos(56, 128, 780, 112), { fontSize: 44, bold: true });
    addText(s, "Decoder-Free World Model · Human Trajectory Manifold Prior · Closed-Loop Merge Evaluation", pos(60, 258, 760, 42), { fontSize: 19, color: C.muted });
    metricCard(s, 60, 398, "10,179", "valid merge trajectories", C.blueLight, C.blue);
    metricCard(s, 250, 398, "6,329", "training episodes", C.tealLight, C.teal);
    metricCard(s, 440, 398, "99.4%", "phase accuracy", C.greenLight, C.green);
    addImage(s, "docs/thesis_figures/fig1_scenes/loc6_merge_scene.png", pos(870, 72, 340, 240), "cover", "loc6 merge scene");
    addImage(s, "docs/thesis_figures/fig1_trajectories/loc6_merge_trajectories.png", pos(850, 345, 380, 240), "contain", "loc6 trajectories");
    addFooter(s, "Tongji stage report | 2026-06-16");
  }

  // 2 Problem
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "高速匝道汇入是闭环交互决策问题", "problem formulation");
    addText(s, "POMDP formulation", pos(58, 136, 360, 28), { fontSize: 20, bold: true, color: C.blue });
    addCard(s, pos(56, 176, 520, 128), "white");
    addText(s, "𝓜 = (𝓢, 𝓐, 𝓞, T, R, γ)     oₜ ∈ ℝ³⁰⁰ˣ³⁰⁰ˣ³     aₜ=[δₜ,uₜ]∈[-1,1]²", pos(86, 212, 460, 58), { fontSize: 22, fontFace: "Georgia" });
    bulletList(s, [
      "有限加速距离内选择 merge gap",
      "主路车辆高速交互，错误动作导致 collision / out-of-road",
      "离线模仿易受分布偏移影响，纯 model-free RL 样本效率低",
      "目标：学习可服务于闭环策略训练的 latent world model",
    ], pos(60, 348, 560, 210), { lineH: 42, dot: C.blue });
    addImage(s, "docs/thesis_figures/fig1_scenes/loc4_merge_scene.png", pos(690, 132, 486, 230), "cover", "merge scene");
    addImage(s, "docs/thesis_figures/fig1_trajectories/loc4_merge_trajectories.png", pos(690, 396, 486, 210), "contain", "merge trajectories");
    addFooter(s);
  }

  // 3 Data source
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "exiD 真实无人机轨迹构建汇入数据集", "data source");
    addCard(s, pos(64, 136, 500, 225), "white");
    addText(s, "Source", pos(92, 164, 160, 28), { fontSize: 22, bold: true, color: C.blue });
    bulletList(s, [
      "exiD v2.1: 7 locations, 93 recordings, 25 FPS",
      "Lanelet2 + OpenDRIVE maps with lanelet-level semantics",
      "Fields: position, velocity, heading, trackId, laneletId",
      "Task label: ramp lanelet → main lanelet transition",
    ], pos(92, 208, 430, 120), { fontSize: 16, lineH: 30, dot: C.blue });
    metricCard(s, 64, 420, "10,179", "valid merge trajectories", C.blueLight, C.blue);
    metricCard(s, 254, 420, "6,329", "train: loc0/2/4/5/6", C.tealLight, C.teal);
    metricCard(s, 444, 420, "3,850", "val: loc1/3", C.purpleLight, C.purple);
    addImage(s, path.join(CURVES, "fig2_merge_statistics.png"), pos(660, 130, 500, 230), "contain", "merge statistics");
    addImage(s, path.join(CURVES, "fig3_trajectory_distributions.png"), pos(660, 390, 500, 210), "contain", "trajectory distributions");
    addFooter(s, "Sources: exiD-derived local statistics and figures under docs/thesis_figures");
  }

  // 4 Data pipeline
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "从 CSV 到可闭环 MetaDrive BEV episode", "data processing");
    const xs = [62, 260, 458, 656, 854, 1052];
    const titles = ["exiD CSV", "Lanelet Mining", "SUMO Net", "MetaDrive", "BEV Render", "track*.npz"];
    const subs = ["tracks / meta", "ramp → main", "OpenDRIVE conversion", "ego + traffic", "300×400 → crop", "obs/action/reward"];
    const fills = [C.blueLight, C.blueLight, C.tealLight, C.tealLight, C.amberLight, C.greenLight];
    xs.forEach((x, i) => {
      pipelineNode(s, x, 230, 150, 95, titles[i], subs[i], fills[i]);
      if (i < xs.length - 1) {
        s.shapes.add({ geometry: "rightArrow", position: pos(x + 155, 258, 42, 38), fill: "slate-300", line: { style: "solid", fill: "none", width: 0 } });
      }
    });
    addCard(s, pos(76, 392, 520, 150), "white");
    addText(s, "核心处理", pos(104, 420, 160, 26), { fontSize: 21, bold: true, color: C.teal });
    bulletList(s, [
      "保持 exiD 与 OpenDRIVE 的本地米制坐标一致",
      "用 laneletId 序列检测 ramp → main 转换",
      "在 MetaDrive 中回放 ego 与周车，支持后续闭环控制",
    ], pos(104, 462, 450, 80), { fontSize: 16, lineH: 28 });
    addCard(s, pos(664, 392, 470, 150), "white");
    addText(s, "样本字段", pos(692, 420, 160, 26), { fontSize: 21, bold: true, color: C.blue });
    addText(s, "bev_images, actions, rewards, dones, positions, lanelet_ids", pos(692, 462, 390, 52), { fontSize: 20, color: C.ink });
    addFooter(s);
  }

  // 5 Technical roadmap
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "技术路线：真实轨迹条件下的闭环世界模型", "technical roadmap");
    addImage(s, path.join(FIG, "technical_roadmap_academic.svg"), pos(36, 112, 1208, 548), "contain", "technical roadmap academic");
    addFooter(s, "Roadmap figure is visual; quantitative evidence is shown in following real-data slides.");
  }

  // 6 Method math
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "解码器无关世界模型：从像素重建转向 latent 正则", "method");
    addCard(s, pos(60, 136, 540, 142), C.tealLight, "teal-200");
    addText(s, "RSSM latent dynamics", pos(90, 162, 280, 28), { fontSize: 22, bold: true, color: C.teal });
    addText(s, "hₜ = fθ(hₜ₋₁, zₜ₋₁, aₜ₋₁)\nzₜ ~ qθ(zₜ | hₜ, eₜ),     ẑₜ ~ pθ(zₜ | hₜ)", pos(90, 204, 470, 54), { fontSize: 21, fontFace: "Georgia" });
    addCard(s, pos(650, 136, 500, 142), C.blueLight, "blue-200");
    addText(s, "Decoder-free objective", pos(680, 162, 300, 28), { fontSize: 22, bold: true, color: C.blue });
    addText(s, "LWM = Lreward + Lcontinue + λB LBarlow + λS LSIGReg + Laux", pos(680, 214, 420, 36), { fontSize: 20, fontFace: "Georgia" });
    addCard(s, pos(60, 340, 540, 150), "white");
    addText(s, "Barlow off-diagonal", pos(90, 366, 300, 28), { fontSize: 22, bold: true });
    addText(s, "Lᵒᶠᶠ = Σᵢ≠ⱼ Cᵢⱼ²", pos(90, 408, 280, 36), { fontSize: 28, fontFace: "Georgia", color: C.ink });
    addText(s, "Only removes feature redundancy; does not force adjacent frames to be invariant.", pos(90, 454, 420, 28), { fontSize: 15, color: C.muted });
    addCard(s, pos(650, 340, 500, 150), "white");
    addText(s, "SIGReg on continuous states", pos(680, 366, 360, 28), { fontSize: 22, bold: true });
    addText(s, "x = [deter, logits]  →  N(0, I)", pos(680, 410, 390, 36), { fontSize: 26, fontFace: "Georgia", color: C.ink });
    addText(s, "Cramér-Wold projections avoid one-hot / Gaussian mismatch.", pos(680, 454, 400, 28), { fontSize: 15, color: C.muted });
    addFooter(s);
  }

  // 7 Baseline failures
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "Baseline 失败不是偶然调参问题", "ablation: failure modes");
    addImage(s, path.join(CURVES, "baseline_failures_real_logs.png"), pos(70, 128, 760, 322), "contain", "baseline failures");
    const rows = [
      ["KL-base", "KL=1.0 from early steps", "posterior collapse"],
      ["SIG-old", "0.0336 → 3.2021", "one-hot / Gaussian mismatch"],
      ["Conclusion", "regularize continuous latent", "not pixels or sampled one-hot"],
    ];
    s.tables.add({ rows: 4, columns: 3, left: 850, top: 150, width: 360, height: 220, values: [["Method", "Observation", "Interpretation"], ...rows] });
    addText(s, "真实日志来源：kl_p2_training_log.jsonl, sigreg_p2_training_log.jsonl", pos(80, 480, 700, 24), { fontSize: 13, color: "slate-500" });
    addFooter(s);
  }

  // 8 Best WM
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "离线世界模型表征已稳定", "world model results");
    addImage(s, path.join(CURVES, "df_traj_vc_ablation_real_logs.png"), pos(56, 124, 600, 250), "contain", "df traj vc ablation");
    addImage(s, path.join(CURVES, "df_traj_vc_vs_base_key.png"), pos(672, 124, 500, 250), "contain", "df traj key");
    metricCard(s, 104, 438, "≈0.001", "Barlow / SIGReg early stable", C.tealLight, C.teal);
    metricCard(s, 310, 438, "0.053", "trajectory loss @ best", C.blueLight, C.blue);
    metricCard(s, 516, 438, "99.4%", "phase accuracy @ step14100", C.greenLight, C.green);
    addText(s, "Interpretation: perception and maneuver-stage representation are no longer the main bottleneck; closed-loop action learning is.", pos(742, 450, 400, 72), { fontSize: 20, color: C.ink });
    addFooter(s);
  }

  // 9 Innovation
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "阶段性创新点：从工程开关包装成方法贡献", "method contributions");
    const contribs = [
      ["Decoder-free RSSM", "Latent distribution regularization instead of pixel reconstruction", C.tealLight, C.teal],
      ["Continuous-state SIGReg", "Cramér-Wold projections on deter/logits", C.blueLight, C.blue],
      ["Dynamics-preserving Barlow", "Off-diagonal decorrelation only", C.greenLight, C.green],
      ["Human trajectory manifold prior", "Geometric regularization around feasible merge corridor", C.amberLight, C.amber],
      ["Phase-conditioned action reward", "Action-sensitive imagination reward by maneuver stage", C.purpleLight, C.purple],
      ["Merge-centered protocol", "success = step ≥ merge_idx+20 and no collision", C.blueLight, C.blue],
    ];
    contribs.forEach((c, i) => {
      const x = 70 + (i % 2) * 560;
      const y = 138 + Math.floor(i / 2) * 128;
      addCard(s, pos(x, y, 510, 94), c[2], "slate-200");
      addText(s, c[0], pos(x + 22, y + 18, 460, 24), { fontSize: 20, bold: true, color: c[3] });
      addText(s, c[1], pos(x + 22, y + 50, 450, 28), { fontSize: 15, color: C.ink });
    });
    addText(s, "Formal wording: ExpH/ExpJ are internal run names; in slides, use “human trajectory manifold prior” and “phase-conditioned action regularization”.", pos(86, 560, 1030, 48), { fontSize: 19, color: C.muted });
    addFooter(s);
  }

  // 10 Closed-loop gap
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "闭环断点：Survival 高不等于 Merge Success", "closed-loop evaluation");
    slide = s;
    const cats = ["Old P4", "P3 variants", "Online v3"];
    s.charts.add("bar", {
      position: pos(76, 148, 560, 330),
      categories: cats,
      series: [
        { name: "Survival", values: [79.5, 79.0, 0], fill: "accent2" },
        { name: "Collision", values: [20.5, 21.0, 0], fill: "accent4" },
        { name: "Merge", values: [0, 0, 0], fill: "accent1" },
      ],
      hasLegend: true,
      yAxis: { maximumScale: 100, majorUnit: 20, majorGridlines: { style: "solid", fill: "slate-200", width: 1 } },
      dataLabels: { showValue: true, position: "outEnd" },
    });
    addCard(s, pos(700, 160, 430, 138), C.amberLight, "amber-200");
    addText(s, "Metric definition", pos(730, 188, 240, 28), { fontSize: 22, bold: true, color: "amber-700" });
    addText(s, "MergeSuccess = 1[t_end ≥ merge_idx + 20 ∧ no collision]", pos(730, 235, 360, 36), { fontSize: 21, fontFace: "Georgia" });
    bulletList(s, [
      "Historical offline BC: low action MSE but distribution shift in closed loop.",
      "P3 imagination variants: similar survival, still 0% merge.",
      "Next stage: optimize merge success, not survival proxy.",
    ], pos(710, 352, 430, 130), { lineH: 34, fontSize: 17, dot: C.amber });
    addFooter(s, "Numbers from docs/analysis/experiment_results.md; use as stage-summary metrics.");
  }

  // 11 Online method
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "当前在线方案：人类先验 + 阶段条件动作正则", "online policy learning");
    addCard(s, pos(64, 140, 510, 165), C.orangeLight, "amber-200");
    addText(s, "Human trajectory manifold prior", pos(94, 170, 390, 30), { fontSize: 24, bold: true, color: "amber-700" });
    addText(s, "r_geo = r_env − α d⊥(p_t, τ_GT) − β |Δψ_t|", pos(94, 220, 420, 40), { fontSize: 24, fontFace: "Georgia" });
    addText(s, "A geometric feasible-corridor prior, not direct expert action cloning.", pos(94, 268, 410, 24), { fontSize: 15, color: C.muted });
    addCard(s, pos(650, 140, 510, 165), C.purpleLight, "violet-200");
    addText(s, "Phase-conditioned action reward", pos(680, 170, 420, 30), { fontSize: 24, bold: true, color: C.purple });
    addText(s, "r_imag = r_phase + Σ P(φ=k|h,z) b_k(a) − λ_c CrashRisk", pos(680, 220, 430, 48), { fontSize: 20, fontFace: "Georgia" });
    addText(s, "Makes imagined returns action-sensitive by maneuver stage.", pos(680, 278, 420, 24), { fontSize: 15, color: C.muted });
    addCard(s, pos(64, 390, 1096, 112), "white");
    bulletList(s, [
      "No offline BC actor checkpoint: --ac-ckpt is deprecated.",
      "Actor is initialized from GT buffer; online anchors use buffer/PID actions only.",
      "Single-track debug: loc6_rec79_t97, merge_idx=59, LOW density.",
    ], pos(92, 420, 1040, 80), { lineH: 28, fontSize: 17, dot: C.purple });
    addFooter(s);
  }

  // 12 Video evidence
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "视频证据：GT 真实轨迹 vs 人类轨迹流形先验", "qualitative evidence");
    addCard(s, pos(80, 142, 480, 410), "white");
    addText(s, "GT reference", pos(104, 166, 260, 26), { fontSize: 22, bold: true, color: C.teal });
    addImage(s, path.join(VIDEO_FRAMES, "gt_loc6_rec79_frame_08s.png"), pos(110, 210, 420, 315), "contain", "gt frame");
    addCard(s, pos(690, 142, 480, 410), "white");
    addText(s, "ExpH episode 460", pos(714, 166, 300, 26), { fontSize: 22, bold: true, color: C.amber });
    addImage(s, path.join(VIDEO_FRAMES, "expH_ep460_frame_08s.png"), pos(720, 210, 420, 315), "contain", "ExpH frame");
    addText(s, "Do not claim final success from this video; use it as qualitative behavior evidence and pair it with lateral deviation / heading error / eval merge curves.", pos(120, 592, 1020, 44), { fontSize: 18, color: C.muted });
    addFooter(s);
  }

  // 13 Evidence map
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "真实数据证据索引：曲线、表格、视频一一对应", "traceability");
    const rows = [
      ["KL collapse", "kl_p2_training_log.jsonl", "wm/kl_loss"],
      ["SIG-old mismatch", "sigreg_p2_training_log.jsonl", "wm/sigreg_loss"],
      ["DF+SIG stability", "df_traj_*_training_log.jsonl", "Barlow / SIGReg / traj loss"],
      ["Historical BC", "bc_traj_*_training_log.jsonl", "bc_loss"],
      ["Human trajectory prior", "expH_gt_traj_guidance", "lateral deviation / heading error"],
      ["Action regularization", "expJ_action_bonus", "action std / phase bonus / eval merge"],
    ];
    s.tables.add({ rows: rows.length + 1, columns: 3, left: 70, top: 130, width: 1080, height: 390, values: [["Claim", "Source", "Visualization"], ...rows] });
    addImage(s, path.join(CURVES, "historical_bc_loss_real_logs.png"), pos(120, 548, 450, 110), "contain", "bc loss");
    addImage(s, path.join(CURVES, "baseline_failures_real_logs.png"), pos(650, 548, 450, 110), "contain", "baseline failures mini");
    addFooter(s);
  }

  // 14 Next steps
  {
    const s = deck.slides.add(); s.background.fill = C.bg;
    addTitle(s, "阶段性结论：表征已稳定，下一步打开闭环成功率", "takeaways");
    bulletList(s, [
      "真实数据闭环管线已建立：exiD → MetaDrive BEV episodes。",
      "Decoder-free RSSM 世界模型训练稳定，phase head 达到约 99.4%。",
      "旧离线 BC / P3 imagination 已定位为负结果：0% merge。",
      "当前在线方向：人类轨迹流形先验 + 阶段条件动作正则 + curriculum。",
    ], pos(76, 145, 640, 190), { lineH: 42, fontSize: 20, dot: C.teal });
    const rows = [
      ["P0", "Verify ExpH logs", "align video with lateral / heading metrics"],
      ["P0", "Verify ExpJ latest run", "action std and eval merge"],
      ["P1", "loc6 → loc0/2 → loc4 curriculum", "increase traffic difficulty gradually"],
      ["P1", "Merge-centered protocol", "step ≥ merge_idx+20 and no collision"],
    ];
    rows.forEach((r, i) => {
      const y = 378 + i * 54;
      addCard(s, pos(78, y, 1080, 44), i < 2 ? C.amberLight : "white", "slate-200");
      addText(s, r[0], pos(100, y + 10, 60, 20), { fontSize: 16, bold: true, color: i < 2 ? "amber-700" : C.teal });
      addText(s, r[1], pos(170, y + 10, 380, 20), { fontSize: 16, bold: true });
      addText(s, r[2], pos(570, y + 10, 520, 20), { fontSize: 16, color: C.muted });
    });
    addFooter(s);
  }

  // Render previews and export
  for (const [i, slide] of deck.slides.items.entries()) {
    const stem = `slide-${String(i + 1).padStart(2, "0")}`;
    await writeBlob(path.join(PREVIEW_DIR, `${stem}.png`), await deck.export({ slide, format: "png", scale: 1 }));
    await fs.writeFile(path.join(PREVIEW_DIR, `${stem}.layout.json`), await (await slide.export({ format: "layout" })).text());
  }
  await writeBlob(path.join(PREVIEW_DIR, "montage.webp"), await deck.export({ format: "webp", montage: true, scale: 1 }));
  const pptx = await PresentationFile.exportPptx(deck);
  await pptx.save(PPTX);
  console.log(JSON.stringify({ pptx: PPTX, preview: PREVIEW_DIR, slides: deck.slides.items.length }, null, 2));
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
