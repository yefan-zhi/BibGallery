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
    #     f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanPSL/2026_ZHI_IASS_Symmetry/ZHI 2026 IASS Symmetry/bib/yefan.bib",
    # )


    # shutil.copy(
    #     "yefan.bib",
    #     f"{bibUpdater.box_root_path[platform]}/YefanBox/YefanPSL/2026_ZHI_Floor_Toolpath/ZHI 2026 Floor Toolpath/bib/yefan.bib",
    # )
