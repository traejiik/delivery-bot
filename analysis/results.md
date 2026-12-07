# Results

Steps until `Delivery/Success` ≥ 90% for 3 summaries in a row (summaries every 10k steps, 3 seeds each).

## Learning rate (beta 5e-3)

| learning rate | seed 1 | seed 2 | seed 3 | mean | SD |
|---|---|---|---|---|---|
| 1e-4 | 290k | 240k | 260k | 263k | 25k |
| 3e-4 | 180k | 140k | 170k | 163k | 21k |
| 1e-3 | 120k | 170k | 190k | 160k | 36k |

## Beta (learning rate 3e-4)

| beta | seed 1 | seed 2 | seed 3 | mean | SD |
|---|---|---|---|---|---|
| 1e-3 | 180k | 160k | 170k | 170k | 10k |
| 5e-3 | 180k | 140k | 170k | 163k | 21k |
| 1e-2 | 200k | 150k | 180k | 177k | 25k |

Beta 5e-3 uses the same three runs as learning rate 3e-4.
