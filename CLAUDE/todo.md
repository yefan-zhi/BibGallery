# 要求
首先，理解这个文件夹里的内容，这是一个本地文献管理系统。

然后，帮我git备份，跳过所有的pdf和图片

然后阅读以下具体要求，在本文件写一份详尽的功能说明。并对模棱两可的问题向我咨询。

# 具体要求
整理文件夹
- 将所有category都放在一个子目录下再分不同category

帮我写一个chrome插件（mac，win），实现以下功能：
- 当我在线阅读非本文件夹的pdf的时候，可以点击插件保存到本文件夹，让我选择category和theme（或者新建），会自动infer citation-key的前半段（authorlastname-year-theme），然后在bibtex里面通过metadata建立对应的bibtex（如果失败则让我手工提供）
- 当我在通过chrome阅读本地的pdf的时候，可以截图，截图后会自动命名并保存在本地同一个文件夹里并更新到html
- 插件下带有各个category的html链接

- html在每一次文件夹内容修改都实时更新的

- 为了效率你可以对html实现模式进行更改

- 其他本文件夹已实现的功能这个插件也要实现

---

# 0. 现状（已完成：理解 + 备份）

## 0.1 当前系统如何工作
| 组成 | 作用 |
|---|---|
| `<Category>/<Category>.bib` | 每个 category 一个 bib，JabRef 维护。共 14 个 category，约 680 条目（AM 299、CG 77、SD 69 …） |
| `<Category>/*.pdf, *.jpg/png` | 文献本体与配图。命名规则：`<citekey> <Title去标点>.pdf`，配图 `<同名>.jpg`、`<同名>2.jpg`、`<同名>3.jpg`… |
| citation key | `Author-Year-Theme[-n]`，例如 `Demaine-2007-Computational-Origami`、`Ahmed-2020-Functionally-Graded-3DP`；`-n` 为同名去重后缀。不符合规则的（如 `tochilkin2024triposr`）归入 theme `Temp` |
| `file` 字段 | JabRef 格式 `:相对文件名:PDF;:xxx.jpg:JPG image;…`，`bib.py` 会把 mac/win 绝对路径改回相对路径 |
| `bib.py` / `bib_update.py` | 遍历非 `.`/`_` 开头的目录 → 解析 bib → 写入派生字段 `theme`、`zuozhe` → 回写 bib → 按 theme 分组生成 `_mac_html/<Category>.html` 与 `_win_html/<Category>.html`（两套只差 `file:///` 绝对路径）→ 合并成 `yefan.bib` → 转 LaTeX 编码 `yefan_latex.bib` → 复制到 CV / Portfolio / 若干论文项目目录 |
| `head.html` | HTML 模板，`|SIDEBAR|`、`|CONTENT|` 占位；左侧 theme 导航，右侧标题卡片 + 配图（点击打开 PDF） |
| `bib_quick_run.py` + `BibUtils.keys_from_tex_file / keys_from_typ_file / keys_to_bib_file` | 从 `.tex` / `.typ` 提取引用 key，生成 `yefan_selected.bib` / `yefan_latex_selected.bib` |
| `bib_temp.py` | 扫描所有 bib 中的特定异常 Unicode 字符 |
| `update_bib_mac.sh` / `update_bib_win.sh` | 用 conda 环境 `bibgallery` 运行 `bib_update.py` |

## 0.2 备份
- 恢复了被删除的 `.gitignore`（忽略 pdf/png/jpg/jpeg/gif/webp/bmp/tiff/svg），并新增忽略 `.DS_Store`、`~$*`、`__pycache__/`、LaTeX 中间文件。
- 提交 `ce52af3` 已 push 到 `origin/main`（github.com/yefan-zhi/BibGallery）。仓库内 0 个 PDF/图片。

---

# 1. 总体架构（建议方案）

Chrome 插件**无法直接读写本地任意文件夹**，也不能监听文件变化，因此需要一个本地后台服务。整体分三层：

```
┌──────────────────────┐   HTTP + SSE (127.0.0.1:随机/固定端口, token)   ┌────────────────────────────┐
│  Chrome 插件 (MV3)    │ ─────────────────────────────────────────────▶ │  BibGallery 本地服务 (Python) │
│  popup / 截图 / 导航   │ ◀───────────────────────────────────────────── │  FastAPI + watchdog          │
└──────────────────────┘                                                  │  复用并重构 bib.py            │
          ▲  打开 http://127.0.0.1:PORT/c/<Category>                       └──────────┬─────────────────┘
          │                                                                          │ 读写
   浏览器里的 Gallery 页面 / 内置 PDF 阅读器 (PDF.js)  ◀── SSE 实时刷新 ──            ▼
                                                                           Library/<Category>/…  (Box 同步)
```

- **本地服务**（Python，沿用 `bibgallery` conda 环境，mac/win 同一套代码）：
  - 负责所有文件操作：保存 PDF、写 bib、保存截图、生成/提供 HTML、合并导出 bib、复制到下游项目。
  - 开机自启：mac 用 `launchd` plist，win 用"任务计划程序"或启动文件夹快捷方式；提供 `install_service_mac.sh` / `install_service_win.ps1`。
  - 只监听 `127.0.0.1`，请求需带首次配对生成的 token，防止网页恶意调用。
- **Chrome 插件**（Manifest V3，unpacked 加载，mac/win 通用）：只做 UI 和抓取，所有落盘交给服务。
- **Gallery 页面**：改为由服务动态渲染（见 §4），不再依赖 mac/win 两套 `file:///` 路径。

> 备选：Native Messaging（插件按需拉起 Python 进程，不常驻）。缺点是无法做"文件夹变化实时更新"，且注册表/manifest 安装更繁琐。故推荐常驻本地服务。

---

# 2. 整理文件夹

## 2.1 目标结构（建议）
```
YefanBibliographies2/
├── Library/                       ← 所有 category 移到这里（名字待定，见问题 Q1）
│   ├── Additive-Manufacturing/
│   │   ├── Additive-Manufacturing.bib
│   │   └── *.pdf / *.jpg
│   └── …
├── server/                        ← 本地服务代码（由 bib.py 重构而来）
│   ├── bibgallery/ (core.py, render.py, metadata.py, watcher.py, api.py, export.py)
│   ├── templates/ (gallery.html, viewer.html)
│   └── config.toml                ← 平台路径、导出目标、端口等，替代 bib_update.py 中的硬编码
├── extension/                     ← Chrome 插件源码
├── tools/                         ← bib_quick_run / bib_temp 等脚本的 CLI 版本
├── exports/  (yefan.bib, yefan_latex.bib, yefan_selected.bib, …)  ← 是否移动见 Q1
├── _archive/
└── CLAUDE/todo.md
```

## 2.2 迁移步骤
1. 关闭 JabRef；`git mv` 移动 14 个 category 目录（PDF/图片用普通 `mv`，因为未被 git 跟踪）。
2. bib 中 `file` 字段是相对 bib 文件的相对路径，category 内部结构不变 → **无需改 bib**。
3. `bib.py` 的扫描根从 `os.listdir()` 改为 `Library/`；`box_root_path`/`current_path` 改从 `config.toml` 读取。
4. JabRef 中重新打开新路径下的 bib（JabRef 的"最近打开"会失效）。
5. 迁移后跑一次全量生成，比对条目数 / pdf 数 / 图片数与迁移前一致。
6. Box 同步：大批量移动约几 GB 文件，需等待 Box 完成后再在 Windows 端使用。

---

# 3. Chrome 插件功能

## 3.1 功能 A：保存在线 PDF 到文献库
**触发**：当前标签页是在线 PDF（URL 以 `.pdf` 结尾或 Content-Type 为 `application/pdf`），或是论文落地页（含 `citation_pdf_url` meta 的出版商页面 / arXiv abs 页）→ 点击插件图标。

**流程**：
1. 插件抓取：PDF 字节（用浏览器会话 fetch，可通过机构登录的付费墙）、页面 URL、来源页的 `citation_*` / Dublin Core meta（若从落地页进入）。
2. 发给服务，服务按优先级获取元数据：
   1. 落地页 `citation_*` meta（标题、作者、年份、期刊、DOI）
   2. 从 URL / PDF 前 2 页文字 / PDF XMP 元数据中正则提取 DOI 或 arXiv ID
   3. DOI → Crossref（`api.crossref.org/works/{doi}` 或 `doi.org` content negotiation 直接取 BibTeX）；arXiv ID → arXiv API
   4. 无 DOI 时用 PDF 标题去 Crossref / Semantic Scholar 搜索，返回候选列表让我选
   5. 全部失败 → 表单让我手动填写 / 粘贴 BibTeX
3. popup 表单（预填，可修改）：
   - **Category**：下拉（现有 category）+ "新建…"
   - **Theme**：根据所选 category 下拉列出该 category 已有 theme（按使用频率排序），+ "新建…"；新建时自动把空格转 `-`
   - **Citation key**：自动生成 `第一作者姓-年份-Theme`，与全库已有 key 冲突时自动加 `-2`、`-3`（与现有 `analyse_citation_key` 的 suffix 规则一致）；可手改
   - **BibTeX 预览**：可编辑文本框
   - **重复检测**：若 DOI / 标题已存在于全库，提示"已存在于 X/key"，可选择取消、仍保存、或只补 PDF
4. 保存：
   - PDF 命名 `<citekey> <Title>.pdf`（标题去除非法字符，与 JabRef 现有自动命名规则一致，长度上限待定）
   - 在 `<Category>.bib` 追加条目，`file = {:<文件名>.pdf:PDF}`，并写入 `theme`、`zuozhe`、`url`、`doi`
   - 触发该 category 的 HTML 更新 + 合并 bib 导出
5. 保存成功后提供按钮："在本地阅读器打开"（直接进入功能 B 截图）。

## 3.2 功能 B：阅读本地 PDF 时截图
**难点**：Chrome 自带 PDF 阅读器（`file:///…pdf`）是受保护页面，插件无法注入框选 UI，也拿不到"当前是哪个本地文件"之外的信息。

**方案（建议）**：服务内置基于 **PDF.js** 的阅读器 `http://127.0.0.1:PORT/view/<citekey>`，Gallery 上点击 PDF 默认用它打开。
- 阅读器工具栏/快捷键（如 `Alt+S`）进入**框选截图**模式，拖拽选区；
- 以 PDF 原始矢量**高分辨率重渲染**选区（而非屏幕截图，清晰度更好，DPI 可配置，默认 200）；
- 自动命名：`<同 PDF 基名>N.jpg`，N 为该条目下一个可用序号（沿用现有 `xxx.jpg, xxx2.jpg, xxx3.jpg` 规则）；
- 保存到 PDF 同目录，追加到 bib 的 `file` 字段（`:xxxN.jpg:JPG image`），Gallery 实时出现该图；
- 阅读器侧边栏显示该条目已有截图，可拖动排序 / 删除（删除同步更新 bib 和文件）。

**兼容**：若我仍用 Chrome 自带阅读器打开本地 `file:///` PDF，插件提供"截取可见区域"：`captureVisibleTab` 截图 → 打开裁剪页 → 裁剪保存。需在插件详情页开启"允许访问文件网址"。文件路径由 URL 反推出 category 与 citekey（不在库内则提示）。

## 3.3 功能 C：Category 导航
- popup 顶部列出所有 category（含条目数），点击在新标签打开对应 Gallery；
- 全库搜索框：按标题 / 作者 / key / theme 搜索，结果直达条目；
- 服务未运行时，popup 显示红色状态和启动说明。

## 3.4 功能 D：迁移现有脚本功能到插件（"设置/工具"页）
| 现有功能 | 插件中的形式 |
|---|---|
| 全量重新生成 HTML（`bib_update.py`） | "重建全部"按钮（一般不需要，因已实时） |
| 合并 `yefan.bib` + 转 `yefan_latex.bib` | 每次库变化后自动执行（防抖） |
| 复制 bib 到 CV / Portfolio / 论文项目 | 设置页管理"导出目标"列表（路径、导出 utf8 版还是 latex 版、启用开关），替代 `bib_update.py` 里注释掉的 `shutil.copy` |
| 从 `.tex` / `.typ` 提取引用 → selected bib | 选择/拖入 tex 或 typ 文件 → 生成 `yefan_selected.bib` 与 LaTeX 版，并列出库中缺失的 key |
| 绝对路径 → 相对路径修正 | 服务在每次读 bib 时自动修正（保留现逻辑） |
| 异常 Unicode 字符检查（`bib_temp.py`） | "库体检"：异常字符、缺 PDF 的条目、文件存在但未登记到 bib、bib 登记但文件不存在、不符合 key 规则的条目 |

---

# 4. HTML 实现方式调整（为了实时与效率）

**现状问题**：每次全量解析 14 个 bib 并写 28 个 HTML；mac/win 两份；需手动运行；`file:///` 链接跨平台不通用。

**新方式**：
- 服务启动时解析全库到内存索引；`watchdog` 监听 `Library/`，**只增量重解析变化的 category**（文件防抖 1s）。
- Gallery 页面由服务动态渲染：`/c/<Category>`，图片和 PDF 经 `/files/<Category>/<file>` 提供 → **一份页面，mac/win 通用**，`_mac_html` / `_win_html` 不再需要。
- 页面通过 SSE（Server-Sent Events）订阅变化：bib 或文件变动后自动刷新受影响的 theme 区块，无需手动刷新。
- 保留 `head.html` 的视觉风格（侧栏 theme 导航、红色 theme 标题、灰色标题卡 + 200px 配图）。
- 图片懒加载（`loading="lazy"`），Additive-Manufacturing 这种上千文件的页面会快很多。可选生成缩略图缓存（`.cache/thumbs/`，被 gitignore）。
- **静态导出（可选，见 Q4）**：仍可按需导出静态 HTML，用于服务未运行时离线浏览。

**写回 bib 的约定**：服务写 bib 时保持 JabRef 兼容格式（tab 缩进、`@Comment{jabref-meta…}` 保留），并写入派生字段 `theme`、`zuozhe`（与现有一致）。写入前对 bib 做时间戳备份到 `.cache/bib_backups/`（保留最近 N 份）。

---

# 5. 非功能要求
- 平台：macOS + Windows，Chrome（也可兼容 Edge）。
- 路径全部从 `config.toml` 读取，按 `platform.system()` 选择，不再硬编码。
- 安全：服务只绑定 127.0.0.1，token 校验，CORS 只允许插件 origin。
- 并发：同一时间只允许一个写操作（文件锁）；检测到 JabRef 同时修改时以磁盘为准重新加载。
- 日志：`server/logs/`，插件里可查看最近错误。

---

# 6. 已确认决定（2026-11-23）
- **Q1** → category 放到 `Library/`；`yefan*.bib` 等导出文件**留在根目录**（下游路径不变）。其他根目录杂项暂不动。
- **Q2** → 本地服务在 **mac 和 win 都运行**；同一时间只允许一台写入（服务启动时在 `Library/.bibgallery.lock` 写入主机名+心跳，另一台检测到有效锁则只读，并在插件中提示/可手动接管）。
- **Q3** → **插件需覆盖我在 JabRef 里做的事**（新增 / 编辑字段 / 改 key / 改 category 或 theme 并重命名文件 / 删除 / 关联文件）。偶尔仍会打开 JabRef，但**以插件/服务写入的版本为准**，可以覆盖 JabRef 的临时修改；服务不必为 JabRef 做冲突合并，只需保持 JabRef 能正常打开的格式。
- **Q4** → **动态渲染为主 + 自动导出静态 HTML**（服务未运行/离线时使用；静态版仍需 mac/win 两套 file:/// 路径或改用相对路径）。

## 6.1 由 Q3 新增的功能：条目管理（替代 JabRef）
Gallery 页面与插件中，每个条目卡片提供：
- **编辑**：表单 + 原始 BibTeX 两种视图；保存时校验 BibTeX 语法。
- **改 key / 移动**：修改 category、theme 或作者/年份 → 新 key → 自动重命名 PDF 与所有配图（`<newkey> <Title>…`）、移动到新 category 目录、更新两个 bib 的 `file` 字段。
- **删除**：条目和文件移入 `Library/.trash/`（可恢复），不直接删除。
- **关联文件**：把已有 PDF/图片拖入卡片 → 按规则重命名并登记。
- **从 DOI / arXiv ID / 粘贴 BibTeX 新建**（无需正在看 PDF）。
- **重新抓取元数据**：用 DOI 补全缺失字段。

# 6.2 仍待确认问题（请逐条回复）





**Q5. 截图方式**：同意以内置 PDF.js 阅读器为主（框选 + 高清重渲染），Chrome 自带阅读器为兼容方案吗？截图格式 jpg 还是 png？新截图在 `file` 字段与 Gallery 中排在末尾即可吗？
- 截图格式无所谓。可以。

**Q6. Theme 规则**：Theme 是否总是"一个 category 下的子分组"，新建 theme 只需在 key 里体现即可（不需要别的注册）？同一 theme 能否跨 category？key 中作者是取第一作者姓（含连字符/重音时如何处理，如 `Jo{\~a}o` → `Joao`？）
- theme在key里体现，也作为bibtex一个字段维护，这样我可以在jabref里方便看。key的连字符重音等都忽略，就是简单的字母大小写。在bibtex里像现在一样维护一个zuozhe字段和key里面的作者名一致，这样我可以在jabref里方便看。
 
**Q7. 元数据**：bib 条目保留哪些字段？（是否需要 abstract、keywords、url；会议论文用 `@inproceedings` 是否 OK；是否统一用 bibtex 而非 biblatex——目前大部分 category 是 bibtex，个别为 biblatex。）Crossref 请求需要一个联系邮箱（polite pool），可以用你的邮箱吗？
- 同一用bibtex。287668875@qq.com试试看

**Q8. 保存入口范围**：除了"正在看的在线 PDF"，是否也要支持在出版商落地页 / Google Scholar 结果页一键保存（自动找 PDF 链接）？没有 PDF 只有元数据的条目是否也允许入库？
- 这个留待之后实现，先不做

**Q9. 重复与移动**：发现重复条目时默认行为？是否需要在 Gallery 上直接修改 category/theme（会触发重命名文件 + 更改 key）？修改 key 是否会影响已有论文中的引用（是否需要保留旧 key 别名）？
- 重复时检查是不是同一个，如果是同一个就提醒，否在为key-2，key-3等等

**Q10. 导出目标**：当前 `bib_update.py` 里复制到 CV Typst、Portfolio Typst、两个论文项目（另两个被注释）。是否做成插件里可开关的列表？是每次库变化自动复制，还是手动点击？
好的做成一个插件里可以修改的列表。

**Q11. 发布方式**：插件以"开发者模式加载已解压扩展"安装即可，还是需要打包发布（Chrome Web Store 私有）？
不用发布。私用。

---

# 7. 实施里程碑（确认问题后开始）
1. 文件夹整理 + `bib.py` 重构为 `server/bibgallery`（含 config.toml），确保生成结果与旧版一致。
2. 本地服务：索引、增量 watcher、动态 Gallery、SSE 实时刷新、导出。
3. 插件 C（导航）+ 服务状态。
4. 插件 A（保存在线 PDF + 元数据 + key 推断）。
5. PDF.js 阅读器 + 插件 B（截图）。
6. 插件 D（工具页：tex/typ 提取、库体检、导出目标）。
7. mac/win 安装脚本与使用说明。

---

# 8. 实施进度（2026-11-23）
- [x] 本地服务 `server/`（仅 stdlib + bibtexparser）：内存索引、1.5s 轮询监听（JabRef/Finder/Box 的改动都会捕获）、SSE 实时刷新、动态 Gallery、PDF.js 阅读器、静态 `_html/` 自动导出、`yefan.bib`/`yefan_latex.bib` 自动导出 + 复制到导出目标（与旧 `bib_update.py` 输出逐字节一致）
- [x] 条目管理：新建（PDF→DOI/arXiv→Crossref/arXiv→标题搜索→手动 BibTeX）、编辑、改 key/category（自动重命名+移动文件）、附加文件、删除到 `.trash`、按 DOI 补全字段、图片排序/删除
- [x] 截图：阅读器内 ✂ Snip / Alt+S，200 DPI 重渲染；Chrome 自带阅读器用"截取可见区域→裁剪"
- [x] 重复检测（DOI/标题）→提醒；不同文献同名 key 自动 -2/-3；新 key 作者部分只保留 ASCII 字母
- [x] 双机写锁（`Library/.bibgallery.lock`，机器 ID 稳定，不随网络变化）、只读模式、接管
- [x] Chrome 插件 `extension/`：保存在线 PDF、本地 PDF 截图/导入、category 链接、全库搜索、Tools 页（导出目标列表、tex/typ 提取 selected bib、库体检/自动关联文件、重建、日志）
- [x] mac/win 启动与开机自启脚本、README
- [x] 迁移到 `Library/`（14 个 category，570 条目；旧 `_mac_html/_win_html` 已删除，改用 `_html/`）
- [x] mac 已安装开机自启（launchd `com.yefan.bibgallery`），服务运行中
- [ ] mac：Chrome 加载插件；win：运行 `install_autostart_win.ps1` + 加载插件
- [ ] Q8（从出版商落地页 / Google Scholar 保存）留待以后
