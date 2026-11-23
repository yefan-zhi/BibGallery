import shutil
from bib import *
import platform

if __name__ == "__main__":

    platform = {"Darwin": "mac", "Windows": "win"}.get(platform.system(), "other")

    bibUpdater = BibUpdater(
        platforms=["mac", "win"],
        current_platform=platform,
        # selected_categories=["Structural-Design"] # optional: only update specific categories
    )

    bibUpdater.generate_html_files_and_collect_bibs("yefan.bib")
    QuickUtils.convert_utf8_file_to_latex_file("yefan.bib", "yefan_latex.bib")
    
    shutil.copy(
        "yefan.bib",
        f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanPortfolio2/Yefan CV Typst/bib/yefan.bib",
    )

    shutil.copy(
        "yefan.bib",
        f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanPortfolio2/Yefan Portfolio Typst/bib/yefan.bib",
    )
    
    # shutil.copy(
    #     "yefan.bib",
    #     f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanResearch/2026_ZHI_Overhang_Trimming/ZHI Overhang Trimming/bib/yefan.bib",
    # )
    
    # shutil.copy(
    #     "yefan.bib",
    #     f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanResearch/2026_ZHI_IASS_Symmetry/ZHI 2026 IASS Symmetry/bib/yefan.bib",
    # )


    shutil.copy(
        "yefan_latex.bib",
        f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanResearch/2026_ZHI_Floor_Toolpath/ZHI_2026_Floor_Toolpath/yefan_latex.bib",
    )

    shutil.copy(
        "yefan_latex.bib",
        f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanResearch/2026_ZHI_Overhang_Trimming/ZHI_2026_Overhang_Trimming/yefan_latex.bib",
    )
