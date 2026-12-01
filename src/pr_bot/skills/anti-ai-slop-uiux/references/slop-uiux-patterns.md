# Anti-AI-Slop UI/UX Pattern Catalog

## Overview
Exhaustive tell → why-slop → fix → severity catalog for identifying and refactoring AI-generated UI patterns.

### 1. Hero Sections
- **Tell**: Centered H1, subtitle, two pill buttons (primary filled + ghost secondary), floating dashboard mockup with purple glow.
- **Why Slop**: Statistical average of every SaaS template from 2021-2023. Communicates zero specific brand value.
- **Fix**: Left-aligned asymmetrical hero, real product screenshot without artificial 3D perspective distortion, single unambiguous primary CTA with text-link secondary.
- **Severity**: HIGH

### 2. Colors & Accents
- **Tell**: Indigo-500, Violet-600, Purple gradient text, neon drop shadows.
- **Why Slop**: LLMs over-index on Tailwind default presets and modern dark-mode Dribbble concepts.
- **Fix**: Purpose-selected brand palette (60-30-10 distribution). High-contrast solid text. Functional shadows with neutral alphas.
- **Severity**: P0 (Auto-block)

### 3. Typography
- **Tell**: Inter for headings and body, `tracking-tighter`, `font-extrabold`, gradient text fill.
- **Why Slop**: Default font in almost all modern frontend starters; lacks character.
- **Fix**: Intentional font pairing, modular type scale, solid accessible colors passing WCAG AA (4.5:1 minimum).
- **Severity**: HIGH

### 4. Cards & Containers
- **Tell**: 3-column symmetric grid, uniform `rounded-2xl`, glassmorphic backdrop-blur, left border accent line.
- **Why Slop**: Formulaic layout pattern seen across thousands of generated templates.
- **Fix**: Differentiated card sizes, content-driven layouts, solid opaque surfaces with crisp subtle borders.
- **Severity**: HIGH

### 5. Microcopy
- **Tell**: "Supercharge your workflow", "Unlock seamless efficiency", "Trusted by 5,000+ teams".
- **Why Slop**: High-entropy buzzwords used when the LLM lacks actual product specifics.
- **Fix**: Actionable, factual value propositions with concrete domain verbs and real proof points.
- **Severity**: HIGH
