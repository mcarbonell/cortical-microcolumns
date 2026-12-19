# Genesis Experimental Log (`Exp 1` – `Exp 4`)

Summary of the four foundational multi-seed (`N = 3`) validation experiments motivating `cortical-microcolumns`:

1. **Synthetic Hidden-Circuit Rediscovery (`Exp 1b`, `L=3, K=8, r=8`, 24 sites, 153.6K dynamic samples):**
   - `PolyCircuit-v2` (`5,856` params) achieved **`MSE = 0.1300 ± 0.0054` (`R^2 = 87.00%`)**, beating `Unshared-Blocks` (`6,320` p, `MSE = 0.3354`), `ALBERT-Tied` (`6,010` p, `0.6139`), `Dense-Iso` (`6,332` p, `0.6315`), and **`Dense-Big` (`149,504` p, `0.2150`, `25.5x` larger)** in half the training steps, while rediscovering the 3 hidden primitives with **`87.5%` purity**.
   - Random local orthogonal rotations (`O(8)` per site) without topographic alignment induced destructive Jacobian cancellation (*Tower of Babel effect*, `MSE = 0.5263`).

2. **Causal Multi-Hop Argument Slots & Position-Invariant Content Routing (`Exp 2` – `Exp 3c`, `L=4, D=64`):**
   - Concatenated argument slots (`[slot_1 || slot_2]`) jumped `1-Hop` accuracy by **`+34.08 pp`** (`38.23% -> 72.31%`) by preventing additive operand collision.
   - Eliminating `(layer, zone)` routing indices (`PolyCol-Content`, `22.5K` p) beat layer-indexed routing by **`+9.7 to +11.6 pp`**, achieved **#1 `2-Hop` accuracy (`24.06%` vs `21.21%` of `220K`-param `GPT-Big`)**, and matched `GPT-Big` global loss (`1.1969` vs `1.1935`) at `10x` compression.
   - Restricting Rayleigh smoothing to cortical interface coordinates (*Smooth Cortex, Sharp Microcolumn*) recovered **`+21.71 pp`** over smoothing internal microcolumn hidden gates.

3. **Real Natural Language (`Exp 4`, `Tiny Shakespeare`, `L=6, D=64 [8x8 torus], T=64`):**
   - Shared `6x6 -> 4x4` toroidal microcolumns (`30,438` core params, `24x` reuse/token) achieved **`3.1002 ± 0.0080 BPC` (`8.58 PPL`)**, beating `GPT-Iso` (`32,304` core, `3.3310 BPC / 10.07 PPL`, `> 5.5 sigma`) and `Unshared-2D-GPT` (`35,712` core, `3.1305 BPC / 8.76 PPL`, `> 3.7 sigma`), while `+dreg` raised 2D-DCT low-frequency energy from `48.2%` to **`72.7%`**.
