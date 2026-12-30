"""Regression tests for scripts/convert_markdown_to_pdf.py TeX/MathJax, CJK bold, and PDF integrity."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import convert_markdown_to_pdf as md2pdf  # noqa: E402


def test_protect_and_restore_preserves_subscripts_norms_and_inequalities() -> None:
    sample = (
        "| Metric | Definition |\n"
        "| :--- | :--- |\n"
        "| `Sobolev_LogAge` | $S_{H^1,\\log} = \\frac{1}{2}r(\\tilde{x}_q,\\tilde{x}_j) "
        "+ \\frac{1}{2}r(\\tilde{v}_{\\log,q},\\tilde{v}_{\\log,j})$ |\n"
        "| **$\\|dx/dt\\|$ vs. $\\|dx/d\\log_2(t+1)\\|$** | $q < 10^{-45}$ and $t > 0$ and $c_r \\in \\{0,1\\}^8$ |\n"
        "| Max $|v|$ | $R^2_{\\text{bin}} = 1 - \\frac{\\sum_b (y_b - \\hat{y}_b)^2}{\\sum_b (y_b - \\bar{y})^2}$ |\n"
        "\n"
        "Inline code `$HOME` and `exp_033_foo_bar` must stay verbatim.\n"
        "\n"
        "```bash\n"
        "echo $VAR_1 $VAR_2\n"
        "```\n"
    )
    protected, tokens = md2pdf.protect_math_in_markdown(sample)

    # All 8 math spans should be protected
    assert len(tokens) == 8
    # Inline code and fenced bash vars must remain untouched
    assert "`$HOME`" in protected
    assert "`exp_033_foo_bar`" in protected
    assert "echo $VAR_1 $VAR_2" in protected
    # No raw underscores or pipes from math should leak into the protected table rows
    assert "\\tilde{x}_q" not in protected
    assert "\\|dx/dt\\|" not in protected
    assert "|v|" not in protected

    restored = md2pdf.restore_math_in_html(protected, tokens)
    assert "$S_{H^1,\\log} = \\frac{1}{2}r(\\tilde{x}_q,\\tilde{x}_j) + \\frac{1}{2}r(\\tilde{v}_{\\log,q},\\tilde{v}_{\\log,j})$" in restored
    assert "$\\|dx/dt\\|$" in restored
    assert "$q &lt; 10^{-45}$" in restored
    assert "$t &gt; 0$" in restored
    assert "$c_r \\in \\{0,1\\}^8$" in restored


def test_cjk_bold_normalization_handles_japanese_punctuation_and_inline_code() -> None:
    sample = (
        "単一のゼロショット `RC-NODE` は**単一統一モデルとして総合最良（best unified model overall）**であり、"
        "**`AD` 関連遺伝子セットスコア（`74.50y` ピーク）**と**低いほど滑らか（振動が少ない）**を示す。\n"
        "コード内の `**kwargs` は変換されない。\n"
        "```python\n"
        "x = a ** 2 + b ** 3\n"
        "```\n"
    )
    fixed = md2pdf.fix_cjk_bold_in_markdown(sample)
    assert "<strong>単一統一モデルとして総合最良（best unified model overall）</strong>" in fixed
    assert "<strong>`AD` 関連遺伝子セットスコア（`74.50y` ピーク）</strong>" in fixed
    assert "<strong>低いほど滑らか（振動が少ない）</strong>" in fixed
    assert "`**kwargs`" in fixed
    assert "x = a ** 2 + b ** 3" in fixed
    # No leftover unparsed ** outside code
    non_code = fixed.split("```python")[0].replace("`**kwargs`", "")
    assert "**" not in non_code


def test_refuses_to_overwrite_markdown_output(tmp_path: Path) -> None:
    src = tmp_path / "a.md"
    dst = tmp_path / "b.md"
    src.write_text("# Title\n", encoding="utf-8")
    dst.write_text("# Original B\n", encoding="utf-8")

    ok = md2pdf.convert_md_to_pdf_and_html(str(src), str(dst))
    assert ok is False
    assert dst.read_text(encoding="utf-8") == "# Original B\n"


@pytest.mark.skipif(
    not (shutil.which("npx") and shutil.which("google-chrome")),
    reason="Requires npx (marked) and google-chrome headless",
)
def test_end_to_end_html_and_pdf_math_cjk_bold_and_toc(tmp_path: Path) -> None:
    md_file = tmp_path / "sample_doc.md"
    pdf_file = tmp_path / "sample_doc.pdf"
    html_file = tmp_path / "sample_doc.html"

    md_file.write_text(
        "# 日本語・TeX レンダリング回帰テスト\n\n"
        "## 1. Sobolev 数式と表\n\n"
        "| 指標 | 定義 | 注意 |\n"
        "| :--- | :--- | :--- |\n"
        "| **`Sobolev_LogAge`** | $S_{H^1,\\log} = \\frac{1}{2}r(\\tilde{x}_q,\\tilde{x}_j) "
        "+ \\frac{1}{2}r(\\tilde{v}_{\\log,q},\\tilde{v}_{\\log,j})$ | テストは**低いほど滑らか（振動が少ない）**と明言。 |\n"
        "| `Mean |Delta_Z| (+1 SD)` | `||dx/dt||` $\\to$ $q < 10^{-45}$ かつ $t > 0$ | Max $|v|$ および $R^2_{\\text{bin,centered}}$ |\n\n"
        "## 2. セクション二\n\nテスト。\n\n"
        "## 3. セクション三\n\nテスト。\n\n"
        "## 4. セクション四\n\n"
        "単一モデル `RC-NODE` は**`AD` 関連遺伝子セットスコア（`74.50y` ピーク）**を捉える。\n",
        encoding="utf-8",
    )

    ok = md2pdf.convert_md_to_pdf_and_html(str(md_file), str(pdf_file))
    assert ok is True
    assert html_file.exists()
    assert pdf_file.exists() and pdf_file.stat().st_size > 1000

    html = html_file.read_text(encoding="utf-8")
    head = html.split("</head>", 1)[0]
    assert "{{" not in head and "}}" not in head
    assert "window.MathJax = {" in head
    assert "<em>q" not in html
    assert "$S_{H^1,\\log} = \\frac{1}{2}r(\\tilde{x}_q,\\tilde{x}_j) + \\frac{1}{2}r(\\tilde{v}_{\\log,q},\\tilde{v}_{\\log,j})$" in html
    assert "<code>Mean |Delta_Z| (+1 SD)</code>" in html
    assert "<code>||dx/dt||</code>" in html
    assert "$q &lt; 10^{-45}$" in html
    assert "$t &gt; 0$" in html
    assert "<strong>低いほど滑らか（振動が少ない）</strong>" in html
    assert 'class="doc-toc"' in html

    if shutil.which("pdftotext"):
        txt = subprocess.run(["pdftotext", str(pdf_file), "-"], capture_output=True, text=True).stdout
        assert "\\frac" not in txt
        assert "\\tilde" not in txt
        assert "**" not in txt
