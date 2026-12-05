"""Consistent Songti Chinese and Times New Roman Latin typography for exiD figures."""
from pathlib import Path

from matplotlib import font_manager
import matplotlib.pyplot as plt


DEFAULT_ZH_FONT = Path('/System/Library/Fonts/Supplemental/Songti.ttc')
DEFAULT_EN_FONT = Path('/System/Library/Fonts/Supplemental/Times New Roman.ttf')


def configure_fonts(zh_font: Path = DEFAULT_ZH_FONT,
                    en_font: Path = DEFAULT_EN_FONT) -> dict[str, str]:
    for path in (zh_font, en_font):
        if not path.exists():
            raise FileNotFoundError(f'required scientific figure font: {path}')
        font_manager.fontManager.addfont(str(path))
    zh_name = font_manager.FontProperties(fname=str(zh_font)).get_name()
    en_name = font_manager.FontProperties(fname=str(en_font)).get_name()
    # Latin glyphs resolve to Times; missing CJK glyphs fall back to Songti.
    plt.rcParams['font.family'] = [en_name, zh_name]
    plt.rcParams['axes.unicode_minus'] = False
    return {'zh': zh_name, 'en': en_name}
