# VERSO

:::{admonition} Early development
:class: warning

VERSO has no release yet and may change.
:::

[VERSO](https://github.com/LeonardoLupori/verso) registers sections to the
Allen mouse atlas by hand. Use it to adjust a LangSlice registration.

```bash
git clone https://github.com/LeonardoLupori/verso.git
cd verso
uv run verso
```

1. **File ‣ Import ‣ QuickNII / VisuAlign project…** and choose the brain's
   `exports/visualign.json`.
2. Adjust sections in **Align** and **Warp**.
3. **Export ‣ For QUINT ‣ VisuAlign JSON…** and count with
   [PyNutil](quint.md), not VERSO's own **Quantify**.
