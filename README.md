# Learn About the Attention Mechanism

A small, step-by-step look at how attention works, built first with **NumPy** and then with **PyTorch**.

## Notebooks

| Notebook | What it covers |
|---|---|
| `learn_with_numpy.ipynb` | Attention from scratch, including a hand-written softmax |
| `learn_with_pytorch.ipynb` | The same example with PyTorch, plus a heatmap of the attention weights |

## How it works

1. **Define** queries (Q), keys (K) and values (V).
2. **Score** how well each query matches each key: `scores = Q · Kᵀ`
3. **Normalize** the scores with softmax, so each row adds up to 1: `weights = softmax(scores)`
4. **Combine** the values using those weights: `context = weights · V`

## Example

The notebooks use 2 queries, 3 keys and 3 values.

| | Key 1 | Key 2 | Key 3 | Context vector |
|---|---|---|---|---|
| **Query 1** | **0.576** | 0.212 | 0.212 | [6.82, 3.18] |
| **Query 2** | 0.212 | 0.212 | **0.576** | [5.00, 5.00] |

Each query gives the most weight to the key it matches best. NumPy and PyTorch produce the same results.

## Run it

```bash
git clone https://github.com/FaijAhamed-ML/learn-about-attention-mechanism.git
cd learn-about-attention-mechanism
pip install numpy torch matplotlib notebook
jupyter notebook
```

## Next steps

- Scaled dot-product attention (divide the scores by √dₖ)
- Self-attention with learnable weight matrices
- Multi-head attention
- Transformers

## Author

**Faijahamed**, aspiring AI/ML engineer · [GitHub](https://github.com/FaijAhamed-ML)
