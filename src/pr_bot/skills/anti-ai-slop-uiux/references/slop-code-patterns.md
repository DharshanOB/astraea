# Anti-AI-Slop Code & Component Patterns

## Overview
Negative patterns and anti-patterns in frontend code generation (React, Jetpack Compose, Tailwind, CSS).

### 1. Arbitrary / Repeated Magic Styling
- **Anti-pattern**: Scattering arbitrary inline utility strings without design tokens (`rounded-[22px]`, arbitrary rgb colors).
- **Fix**: Centralized theme tokens, semantic color roles, explicit typography styles.

### 2. Missing States & Accessibility
- **Anti-pattern**: Stateless components lacking loading, disabled, empty, focus, and error states. Omitting `prefers-reduced-motion` and keyboard accessibility.
- **Fix**: Exhaustive state coverage, visible high-contrast focus rings, semantic HTML / Compose accessibility semantics, respecting reduced motion settings.

### 3. Gratuitous Micro-Animations
- **Anti-pattern**: Wrapping every card in `framer-motion` with `whileHover={{ scale: 1.05 }}` and 500ms spring physics.
- **Fix**: Snappy (100-200ms) subtle state transitions using opacity/transform only. Zero layout shifting on hover.
