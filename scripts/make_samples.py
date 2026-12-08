"""Create the original fictional sample files used by tests, benchmarks and the demo.

Usage: python -m scripts.make_samples
Audio: no offline text-to-speech engine ships with this project; on macOS run
  bash scripts/make_sample_audio.sh
"""

from pathlib import Path

OUT = Path("datasets/samples")

POLICY = """NeuroRoute Technologies — Employee Operations Policy
Policy ID: NR-2026-47
Classification: Original fictional demonstration document. Not a real company policy.

Leave and Working Arrangements:
Annual paid leave: 24 days per employee per calendar year.
Remote work allowance: 12 days per month.
Probation period: 90 days from the joining date.

Learning and Development:
Annual professional certification reimbursement: ₹18,500 per employee.
Annual employee training allowance: ₹25,000 per employee.
Reimbursement claims must be submitted within 30 days of course completion.

Security Requirements:
Multi-factor authentication is mandatory for all company systems.
Passwords must never be shared, including with managers or IT staff.

Projects:
Internal demonstration project codename: SilverOrbit-729.
The codename must not be used in external communication.
"""

SALES = "Month,Sales\nJanuary,12000\nFebruary,15000\nMarch,18000\nApril,21000\nMay,24000\n"


def pdf():
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(OUT / "sample_company_policy.pdf"), pagesize=A4)
    c.setTitle("NeuroRoute Technologies Policy NR-2026-47 (fictional)")
    try:
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        for candidate in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/Library/Fonts/Arial Unicode.ttf", "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"):
            if Path(candidate).exists():
                pdfmetrics.registerFont(TTFont("Uni", candidate))
                font = "Uni"
                break
        else:
            font = "Helvetica"
    except Exception:
        font = "Helvetica"
    pages = POLICY.split("Learning and Development:")
    pages[1] = "Learning and Development:" + pages[1]
    for page in pages:
        y = 800
        for line in page.splitlines():
            text = line if font == "Uni" else line.replace("₹", "INR ").replace("—", "-")
            c.setFont(font, 11)
            c.drawString(50, y, text)
            y -= 18
        c.showPage()
    c.save()


def chart():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4), dpi=120)
    labels, values = ["Product A", "Product B", "Product C", "Product D"], [120, 180, 90, 210]
    bars = ax.bar(labels, values, color=["#3b82f6", "#22c55e", "#f59e0b", "#a855f7"])
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 4, f"{v}", ha="center", fontsize=11)
    ax.set_ylabel("Units sold")
    ax.set_title("Units sold by product (fictional sample)")
    ax.set_ylim(0, 240)
    fig.tight_layout()
    fig.savefig(OUT / "sample_chart.png", metadata={"Software": None})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_company_policy.txt").write_text(POLICY)
    (OUT / "sample_sales.csv").write_text(SALES)
    pdf()
    chart()
    print("Created:", ", ".join(sorted(p.name for p in OUT.iterdir())))


if __name__ == "__main__":
    main()
