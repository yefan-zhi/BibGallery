"""Chinese names: which part is the surname ('张三' -> '张', '欧阳修' -> '欧阳'). Keys keep the characters."""

__author__ = "Yefan Zhi"

import re

# compound surnames (simplified and traditional); any other Chinese name has a one-character surname
COMPOUND = set("""
欧阳 歐陽 司马 司馬 上官 诸葛 諸葛 东方 東方 皇甫 尉迟 尉遲 公孙 公孫 慕容 令狐 夏侯 长孙 長孫 宇文 司徒 司空
澹台 澹臺 端木 轩辕 軒轅 呼延 南宫 南宮 万俟 萬俟 单于 單于 闻人 聞人 东郭 東郭 西门 西門 申屠 钟离 鍾離
百里 太史 公羊 赫连 赫連 拓跋 独孤 獨孤 第五 谷梁 穀梁 宰父 濮阳 濮陽 淳于 仲孙 仲孫 叔孙 叔孫 巫马 巫馬
公西 漆雕 乐正 樂正 壤驷 壤駟 公良 段干 左丘 梁丘 东门 東門 微生 羊舌 梁丘 亓官 司寇 子车 子車 颛孙 顓孫
""".split())

HAN = "㐀-䶿一-鿿豈-﫿"
HAN_RUN = re.compile(f"[{HAN}]+")


def has_han(s: str) -> bool:
    return bool(HAN_RUN.search(s or ""))


# how the names of organisations end (蚂蚁集团, 西南财经大学, 中国人民银行, 国际劳工组织, 全国人民代表大会 ...)
_ORG_END = re.compile("(集团|公司|大学|学院|学校|银行|研究院|研究所|研究中心|中心|委员会|代表大会|组织|协会|学会|基金会|"
                      "政府|办公室|部|局|署|院|厅|处|会|社|所|报|網|网|集團|銀行|組織|協會|學會|辦公室|政府)$")


def is_organisation(name: str) -> bool:
    """A Chinese name too long for a person (more than four characters), or of four ending like an organisation's
    (蚂蚁集团). Shorter names are people's, whatever their last character (黄会, 李部)."""
    name = name.strip()
    return len(name) > 4 or (len(name) == 4 and bool(_ORG_END.search(name)))


def surname_of(name: str) -> str:
    """The surname of a Chinese name written surname first, no space: '张三' -> '张', '欧阳修' -> '欧阳'.
    Two characters that make a compound surname only count as one with a given name after them.
    An organisation ('中国人民银行', '蚂蚁集团') is kept whole."""
    name = name.strip()
    if is_organisation(name):
        return name
    if len(name) >= 3 and name[:2] in COMPOUND:
        return name[:2]
    return name[:1]
