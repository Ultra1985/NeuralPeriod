import { useEffect, useRef, useState, type RefObject } from "react";
import { AnimatePresence, motion, useReducedMotion, useScroll, useTransform } from "framer-motion";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import { predictions, REPO_URL } from "../lib/predictions.ts";
import { formatNmse } from "../lib/format.ts";

gsap.registerPlugin(ScrollTrigger);

type Draw = (c: CanvasRenderingContext2D, w: number, h: number, t: number) => void;

/** DPR-aware canvas loop that sleeps while offscreen. `animate=false` draws a single frame. */
function useCanvas(ref: RefObject<HTMLCanvasElement | null>, draw: Draw, animate: boolean) {
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d")!;
    let raf = 0;
    let visible = true;
    const size = () => {
      const dpr = Math.min(devicePixelRatio || 1, 2);
      canvas.width = canvas.clientWidth * dpr;
      canvas.height = canvas.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };
    const frame = (t: number) => {
      if (visible) draw(ctx, canvas.clientWidth, canvas.clientHeight, t / 1000);
      if (animate) raf = requestAnimationFrame(frame);
    };
    size();
    frame(0);
    if (animate) raf = requestAnimationFrame(frame);
    const ro = new ResizeObserver(() => {
      size();
      if (!animate) frame(0);
    });
    ro.observe(canvas);
    const io = new IntersectionObserver(([e]) => (visible = e.isIntersecting));
    io.observe(canvas);
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
    };
  }, [ref, draw, animate]);
}

/* ───────────── 1. Hero: cursor-reactive wave field ───────────── */

const LINE_1 = "Train on cycles.";
const LINE_2 = "Predict beyond them.";

function Line({ text, className }: { text: string; className: string }) {
  return (
    <motion.span
      aria-label={text}
      className={`block overflow-hidden pb-[0.08em] ${className}`}
      variants={{ show: { transition: { staggerChildren: 0.03 } } }}
    >
      {text.split(" ").map((word, w) => (
        <span key={w} className="mr-[0.26em] inline-block whitespace-nowrap">
          {[...word].map((ch, i) => (
            <motion.span
              key={i}
              aria-hidden="true"
              className="inline-block"
              variants={{ hidden: { y: "115%", rotate: 8 }, show: { y: 0, rotate: 0 } }}
              transition={{ type: "spring", stiffness: 140, damping: 18 }}
            >
              {ch}
            </motion.span>
          ))}
        </span>
      ))}
    </motion.span>
  );
}

function Hero() {
  const reduce = !!useReducedMotion();
  const ref = useRef<HTMLCanvasElement>(null);
  const mouse = useRef({ x: -999, y: 0 });
  const layers = [
    { f: 0.006, s: 0.9, a: 70, c: "34,211,238", y: 0.8 },
    { f: 0.0042, s: -0.6, a: 95, c: "167,139,250", y: 0.84 },
    { f: 0.0085, s: 1.3, a: 42, c: "251,191,36", y: 0.88 },
  ];
  const draw: Draw = (c, w, h, t) => {
    c.clearRect(0, 0, w, h);
    c.lineWidth = 2;
    for (const L of layers) {
      c.beginPath();
      c.strokeStyle = `rgba(${L.c},0.9)`;
      c.shadowColor = `rgba(${L.c},0.8)`;
      c.shadowBlur = 18;
      for (let x = 0; x <= w; x += 4) {
        const bump = Math.exp(-((x - mouse.current.x) ** 2) / (2 * 140 ** 2));
        const y = h * L.y + Math.sin(x * L.f * 2 + t * L.s) * L.a - bump * 90 * Math.sin(t * 3 + x * 0.02) - bump * 40;
        x ? c.lineTo(x, y) : c.moveTo(x, y);
      }
      c.stroke();
    }
    c.shadowBlur = 0;
  };
  useCanvas(ref, draw, !reduce);

  return (
    <section
      id="top"
      className="relative flex min-h-dvh items-center overflow-hidden"
      onPointerMove={(e) => (mouse.current = { x: e.clientX, y: e.clientY })}
      onPointerLeave={() => (mouse.current.x = -999)}
    >
      <div className="grid-bg pointer-events-none absolute inset-0" aria-hidden="true" />
      <canvas ref={ref} className="absolute inset-0 h-full w-full" aria-hidden="true" />
      <div className="relative z-10 mx-auto w-full max-w-7xl px-5 pb-24 pt-28 sm:px-8">
        <motion.p
          initial={{ opacity: 0, x: -20 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ delay: 0.1 }}
          className="font-mono text-xs uppercase tracking-[0.3em] text-cyan"
        >
          <span className="mr-3 inline-block h-2 w-2 animate-pulse rounded-full bg-cyan" aria-hidden="true" />
          Open research · periodic extrapolation
        </motion.p>
        <motion.h1
          initial="hidden"
          animate="show"
          variants={{ show: { transition: { staggerChildren: 0.35, delayChildren: 0.2 } } }}
          className="mt-6 text-[clamp(2.75rem,8.4vw,8rem)] font-bold uppercase leading-[0.9] tracking-[-0.04em]"
        >
          <Line text={LINE_1} className="text-fg" />
          <Line text={LINE_2} className="text-stroke" />
        </motion.h1>
        <motion.p
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 1.4 }}
          className="mt-8 max-w-xl text-lg text-soft [text-shadow:0_0_14px_#020617,0_0_4px_#020617]"
        >
          Neural networks fit a sine wave to near-perfection, then fall apart one step past the training edge. Move your
          cursor through the waves. Scroll to watch four models fail, and one succeed.
        </motion.p>
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.7 }}
          className="mt-10 flex flex-wrap gap-3"
        >
          <a
            href="#scene"
            className="inline-flex min-h-12 items-center rounded-full bg-cyan px-7 font-semibold text-bg transition-transform duration-200 hover:scale-105"
          >
            Watch them break ↓
          </a>
          <a
            href={REPO_URL}
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-12 items-center rounded-full border border-line bg-surface/60 px-7 font-semibold backdrop-blur transition-colors duration-200 hover:border-cyan/60"
          >
            View the code<span className="sr-only"> (opens in a new tab)</span>
          </a>
        </motion.div>
      </div>
    </section>
  );
}

/* ───────────── 2. Pinned scroll scene (GSAP ScrollTrigger) ───────────── */

const INTRO = 0.12;
const STEP = (1 - INTRO) / 4;
const MODELS = [
  { key: "mlp", label: "MLP", color: "#fbbf24", note: "Perfect inside the lines. Then it collapses." },
  { key: "siren", label: "SIREN", color: "#a78bfa", note: "Sine activations, zero training error. Still lost." },
  { key: "snake", label: "Snake", color: "#fb7185", note: "Better than the MLP. Still worse than a flat line." },
  { key: "search", label: "Frequency search", color: "#22d3ee", note: "Find ω explicitly. Extrapolation, solved." },
] as const;

const phaseOf = (p: number) => (p < INTRO ? -1 : Math.min(3, Math.floor((p - INTRO) / STEP)));
const clamp01 = (v: number) => Math.min(1, Math.max(0, v));

function Scene() {
  const reduce = !!useReducedMotion();
  const wrap = useRef<HTMLElement>(null);
  const pin = useRef<HTMLDivElement>(null);
  const cv = useRef<HTMLCanvasElement>(null);
  const target = useRef(reduce ? 1 : 0);
  const shown = useRef(reduce ? 1 : 0);
  const [phase, setPhase] = useState(reduce ? 3 : -1);
  const [pct, setPct] = useState(0);

  useEffect(() => {
    if (reduce || !wrap.current || !pin.current) return;
    const st = ScrollTrigger.create({
      trigger: wrap.current,
      start: "top top",
      end: "bottom bottom",
      scrub: true,
      onUpdate: (s) => {
        target.current = s.progress;
        setPhase(phaseOf(s.progress));
        setPct(Math.round(s.progress * 100));
      },
    });
    return () => st.kill();
  }, [reduce]);

  const { x, truth, trainEnd } = predictions;
  const x1 = x[x.length - 1];
  const draw: Draw = (c, w, h) => {
    shown.current += (target.current - shown.current) * 0.12;
    const p = shown.current;
    const padX = Math.min(64, w * 0.05);
    const sx = (v: number) => padX + (v / x1) * (w - padX * 2);
    const sy = (v: number) => h * 0.56 - (v * h * 0.5) / 2.2;
    c.clearRect(0, 0, w, h);

    // training region + boundary
    const te = sx(trainEnd);
    c.fillStyle = "rgba(34,211,238,0.05)";
    c.fillRect(padX, 0, te - padX, h);
    c.strokeStyle = "rgba(34,211,238,0.55)";
    c.setLineDash([6, 8]);
    c.beginPath();
    c.moveTo(te, 0);
    c.lineTo(te, h);
    c.stroke();
    c.setLineDash([]);
    c.fillStyle = "rgba(148,163,184,0.9)";
    c.font = "12px 'Fira Code Variable', monospace";
    const ly = w < 640 ? 148 : 112; // clear the HUD counter on narrow screens
    c.fillText("TRAINING", te - 78, ly);
    c.fillText("UNSEEN →", te + 12, ly);

    const trace = (ys: number[], reveal: number, color: string, width: number, alpha: number, glow: number) => {
      const last = Math.floor(reveal * (x.length - 1));
      if (last < 1) return null;
      c.save();
      c.beginPath();
      c.rect(0, 0, w, h);
      c.clip();
      c.globalAlpha = alpha;
      c.strokeStyle = color;
      c.lineWidth = width;
      c.shadowColor = color;
      c.shadowBlur = glow;
      c.beginPath();
      for (let i = 0; i <= last; i++) (i ? c.lineTo : c.moveTo).call(c, sx(x[i]), sy(ys[i]));
      c.stroke();
      c.restore();
      return { px: sx(x[last]), py: Math.max(-40, Math.min(h + 40, sy(ys[last]))) };
    };

    c.setLineDash([2, 7]);
    trace(truth, clamp01(p / INTRO), "#e2e8f0", 2, 0.9, 0);
    c.setLineDash([]);

    const active = phaseOf(p);
    MODELS.forEach((m, k) => {
      const start = INTRO + k * STEP;
      if (p < start) return;
      const r = clamp01((p - start) / (STEP * 0.85));
      const reveal = (trainEnd + r * (x1 - trainEnd)) / x1;
      const head = trace(predictions.single[m.key].prediction, reveal, m.color, k === active ? 3.5 : 2, k === active ? 1 : 0.2, k === active ? 22 : 0);
      if (head && k === active && r < 1) {
        c.beginPath();
        c.fillStyle = m.color;
        c.shadowColor = m.color;
        c.shadowBlur = 30;
        c.arc(head.px, head.py, 6, 0, Math.PI * 2);
        c.fill();
        c.shadowBlur = 0;
      }
    });
  };
  useCanvas(cv, draw, true);

  const m = phase >= 0 ? MODELS[phase] : null;
  const nmse = m ? predictions.single[m.key].extrapolationNmse : null;

  return (
    <section id="scene" ref={wrap} className="relative" style={{ height: reduce ? "100dvh" : "520dvh" }}>
      <div ref={pin} className="sticky top-0 h-dvh overflow-hidden">
        <div className="grid-bg pointer-events-none absolute inset-0 opacity-60" aria-hidden="true" />
        <canvas
          ref={cv}
          role="img"
          aria-label="A sine wave with a training boundary. Four models are drawn in turn: MLP, SIREN and Snake drift from the true wave beyond the boundary, while the frequency-search model keeps matching it."
          className="absolute inset-0 h-full w-full"
        />
        <div className="pointer-events-none relative z-10 mx-auto flex h-full max-w-7xl flex-col justify-between px-5 pb-10 pt-24 sm:px-8">
          <div className="flex items-start justify-between font-mono text-xs uppercase tracking-[0.25em] text-muted">
            <span>{phase < 0 ? "Setup" : `Model ${phase + 1} / 4`}</span>
            <span>{pct}%</span>
          </div>
          <div aria-live="polite">
            <AnimatePresence mode="wait">
              <motion.div
                key={phase}
                initial={{ opacity: 0, y: 40, filter: "blur(12px)" }}
                animate={{ opacity: 1, y: 0, filter: "blur(0px)" }}
                exit={{ opacity: 0, y: -30, filter: "blur(8px)" }}
                transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
              >
                {m ? (
                  <>
                    <p className="text-[clamp(2.5rem,8vw,7rem)] font-bold uppercase leading-none tracking-[-0.04em]" style={{ color: m.color, textShadow: `0 0 40px ${m.color}66` }}>
                      {m.label}
                    </p>
                    <p className="mt-4 max-w-xl text-lg text-soft">{m.note}</p>
                    <p className="mt-4 font-mono text-sm text-muted">
                      extrapolation NMSE{" "}
                      <span className="text-2xl font-semibold" style={{ color: m.color }}>
                        {nmse === 0 ? "≈ 0" : formatNmse(nmse!)}
                      </span>{" "}
                      <span className="text-xs">(1.00 = a flat line)</span>
                    </p>
                  </>
                ) : (
                  <>
                    <p className="text-[clamp(2.5rem,8vw,7rem)] font-bold uppercase leading-none tracking-[-0.04em]">Learn 0 → 4π.</p>
                    <p className="mt-4 max-w-xl text-lg text-soft">
                      Every model sees the same training window. The dotted line is the truth. Keep scrolling.
                    </p>
                  </>
                )}
              </motion.div>
            </AnimatePresence>
            <div className="mt-8 h-1 w-full overflow-hidden rounded-full bg-raised" aria-hidden="true">
              <div className="h-full rounded-full bg-cyan" style={{ width: `${pct}%`, boxShadow: "0 0 16px #22d3ee" }} />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}

/* ───────────── 3. Scroll-linked results ticker ───────────── */

function Ticker() {
  const { scrollYProgress } = useScroll();
  const x = useTransform(scrollYProgress, [0, 1], ["0%", "-55%"]);
  const s = predictions.single;
  const items = [
    `MLP ${formatNmse(s.mlp.extrapolationNmse)}`,
    `SIREN ${formatNmse(s.siren.extrapolationNmse)}`,
    `SNAKE ${formatNmse(s.snake.extrapolationNmse)}`,
    `FLAT LINE 1.00`,
    `FREQUENCY SEARCH ≈ 0`,
  ];
  const row = [...items, ...items, ...items];
  return (
    <div className="overflow-hidden border-y border-line py-6" aria-label={`Extrapolation error: ${items.join(", ")}`} role="img">
      <motion.div style={{ x }} className="flex w-max gap-10 whitespace-nowrap text-[clamp(2.5rem,7vw,6rem)] font-bold uppercase leading-none tracking-[-0.03em]" aria-hidden="true">
        {row.map((t, i) => (
          <span key={i} className={i % 2 ? "text-stroke" : "text-fg"}>
            {t} <span className="text-cyan">✕</span>
          </span>
        ))}
      </motion.div>
    </div>
  );
}

export function Stage() {
  return (
    <>
      <Hero />
      <Scene />
      <Ticker />
    </>
  );
}
