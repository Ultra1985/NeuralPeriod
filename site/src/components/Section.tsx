import type { ReactNode } from "react";
import { motion, useReducedMotion } from "framer-motion";

interface SectionProps {
  id: string;
  eyebrow: string;
  title: string;
  lede?: ReactNode;
  children: ReactNode;
}

/** Consistent section frame with a single scroll-reveal for the heading. */
export function Section({ id, eyebrow, title, lede, children }: SectionProps) {
  const reduce = useReducedMotion();

  const num = eyebrow.match(/^\d+/)?.[0];

  return (
    <section id={id} aria-labelledby={`${id}-title`} className="relative overflow-hidden py-24 sm:py-32">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-px bg-gradient-to-r from-transparent via-cyan/60 to-transparent" aria-hidden="true" />
      {num ? (
        <span
          aria-hidden="true"
          className="text-stroke pointer-events-none absolute -top-4 right-4 select-none text-[clamp(9rem,26vw,24rem)] font-bold leading-none opacity-[0.14] sm:right-10"
        >
          {num}
        </span>
      ) : null}
      <div className="relative mx-auto max-w-6xl px-5 sm:px-8">
        <header className="mb-12 max-w-5xl">
          <motion.p
            initial={reduce ? false : { opacity: 0, x: -16 }}
            whileInView={{ opacity: 1, x: 0 }}
            viewport={{ once: true, margin: "-80px" }}
            transition={{ duration: 0.5 }}
            className="font-mono text-xs uppercase tracking-[0.3em] text-cyan"
          >
            {eyebrow}
          </motion.p>
          <motion.h2
            id={`${id}-title`}
            initial={reduce ? "show" : "hidden"}
            whileInView="show"
            viewport={{ once: true, margin: "-80px" }}
            className="mt-4 overflow-hidden pb-[0.08em] text-[clamp(2rem,4.8vw,4.5rem)] font-bold uppercase leading-[0.95] tracking-[-0.04em]"
          >
            <motion.span
              className="block"
              variants={{ hidden: { y: "110%" }, show: { y: 0 } }}
              transition={{ type: "spring", stiffness: 90, damping: 18 }}
            >
              {title}
            </motion.span>
          </motion.h2>
          {lede ? (
            <motion.p
              initial={reduce ? false : { opacity: 0, y: 14 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true, margin: "-80px" }}
              transition={{ duration: 0.55, delay: 0.15 }}
              className="mt-6 max-w-2xl text-lg text-soft"
            >
              {lede}
            </motion.p>
          ) : null}
        </header>
        {children}
      </div>
    </section>
  );
}

/** Fade-up wrapper for blocks inside a section. */
export function Reveal({
  children,
  delay = 0,
  className,
}: {
  children: ReactNode;
  delay?: number;
  className?: string;
}) {
  const reduce = useReducedMotion();
  return (
    <motion.div
      className={className}
      initial={reduce ? false : { opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "-60px" }}
      transition={{ duration: 0.55, delay, ease: [0.22, 1, 0.36, 1] }}
    >
      {children}
    </motion.div>
  );
}
