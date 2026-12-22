# BibGallery

一个以 BibTeX 为核心的本地文献库，支持 mac 和 win。

- **以 BibTeX 为准**：每个 category 一个 `.bib`，PDF、截图和笔记都记在条目里。
- **收集**：在 Chrome 打开论文 PDF，一键保存，自动补全 BibTeX 和命名。
- **笔记和检索**：阅读时框选截图、记笔记，画廊里一眼可见；搜索和筛选快速定位。
- **导出**：自动合并导出总 bib（含 LaTeX 编码版）到论文文件夹，或一键复制单条。默认不导出 abstract、笔记（biji）和 BibGallery 自己的字段（file、star、pending、complete），可在 Tools → Export targets → Fields exported 里分别勾选。
- **问 AI**：用自己的 Claude 或 ChatGPT 问整个文献库，回答附原文页码。

## 安装

1. **获取代码**：`git clone` 这个 repo。之后更新只需 `git pull`，再点插件弹窗里的 **↻** 重启服务（插件本身在 `chrome://extensions` 里点刷新）。你的库和个人设置都不在 git 里，pull 不会覆盖。有新版本时会提醒你：系统通知（每个版本一次）、插件图标上的红色 **↑**、Landing Page 顶部的提示条（Tools → Updates 里可关掉自动检查）。
2. **Python 依赖**：Python 3.14+，以及 `bibtexparser` 2.x（读写 bib）、`pypdfium2`（全文索引）、`Pillow`（图片转 JPEG）：

   ```
   pip install "bibtexparser>=2.0.0b1" pypdfium2 Pillow
   ```
3. **让服务常驻**（每台机器一次）
   - mac：运行 `server/install_autostart_mac.sh`。用 launchd 登录时启动，退出或崩溃后自动重启。日志在 `~/Library/Logs/bibgallery.log`。
   - win：`powershell -ExecutionPolicy Bypass -File server\install_autostart_win.ps1`。在“启动”文件夹放一个快捷方式，登录时在后台启动；加 `-Uninstall` 移除；默认用 `C:\ProgramData\Anaconda3\envs\bibgallery\pythonw.exe`，别的 Python 用 `-Python <pythonw.exe 的路径>` 指定。日志在 `server\state\service-win.log`。

     > **Note（win）：↻ 重启不成功时手动重启。** 2.10.2 以前的版本在 Windows 后台（pythonw）运行时，↻ 重启会静默失败：旧服务一直在跑，30 秒后提示 “did not come back”。更新到 2.10.2 后要手动重启一次，之后 ↻ 就正常了。在 PowerShell 里：
     >
     > ```powershell
     > # 停掉正在运行的服务
     > Get-CimInstance Win32_Process | ? { $_.CommandLine -like '*server\run.py*' } | % { Stop-Process -Id $_.ProcessId -Force }
     > # 从“启动”文件夹的快捷方式再启动
     > Start-Process "$([Environment]::GetFolderPath('Startup'))\BibGallery.lnk"
     > ```
     >
     > 插件弹窗左上角圆点变绿即已重启。还不行就看 `server\state\service-win.log` 最后几行（重启失败的原因会写在这里）。换了 Python 环境（例如 `bibgallery314`）时，用 `-Python` 重新运行一次 `install_autostart_win.ps1`，快捷方式就会改用新环境。
   - 临时手动运行：`server/start_mac.command` / `server\start_win.bat`。
   - 插件弹窗左上角的圆点显示服务是否连上；修改代码后点弹窗里的 **↻** 重启服务。
4. **Chrome 插件**：`chrome://extensions` → 开启开发者模式 → “加载已解压的扩展程序”，选 `extension/`。在插件详情中开启 **允许访问文件网址**。然后点工具栏的拼图图标，把 BibGallery **固定（pin）** 到工具栏，大部分操作都从它的弹窗开始（也可以按 `Alt+B` / `⌥B` 打开）。
   - **建议**：把电脑上 PDF 的默认打开方式设为 Chrome（mac：Finder 里选中一个 PDF → 显示简介 → 打开方式选 Chrome →「全部更改」；win：设置 → 应用 → 默认应用 → `.pdf` 选 Chrome）。这样双击任何 PDF 都在 Chrome 里打开，插件马上就能用：库外的 PDF 一键存进库，库里的 PDF 一键转到 BibGallery 阅读器截图、记笔记，和 BibGallery 无缝衔接。
5. **多台机器**：把库放在共享位置（云盘同步文件夹或网络位置），多台机器就能共用。这时有 writer lock：同一时间只有一台写入，其他只读但实时显示更新；需要时在 Tools → **Take over writer lock** 接管。
6. **向 AI 提问（可选）**：Tools → Settings → **Set up Claude** / **Set up ChatGPT**，见下文“向 AI 提问”。
7. **个人设置**：在 Tools → Settings 里设置 bib 名字、你的名字（用于“我的作品”筛选）、export targets 等，保存在 `server/settings.json`。第一次保存时自动生成，不进 git。

## 核心规则

- **以 BibTeX 为准**：每个 category 一个 `<Category>.bib`，条目、PDF、图片和笔记都由 bib 记录（`file`、`biji` 等字段）。每次写入前自动备份旧 bib。
- **Category**：大的研究领域，对应 `Library/` 下的一个文件夹，如 `Additive-Manufacturing`。
- **Theme**：category 内的小主题，是 key 的第三段；画廊在每个 category 内按 theme 分组。
- **Key**：`Author-Year-Theme[-n]`，如 `Smith-2020-Shell`，重名时加 `-2`、`-3`。中文作者直接用中文姓：`张三` / `张, 三` / `张 三` → `张-2024-…`，复姓 `欧阳修` → `欧阳-…`。改 key 时，PDF 和图片会一起重命名。
- **文件命名**：PDF 为 `<key> <Title>.pdf`，截图为 `<key> <Title> 1.jpg`、`… 2.jpg`、`… 3.jpg`。每个条目只有一个 PDF。
- **文件保存**：全部自动完成。导入的 PDF 和截图存进条目所在 category 的文件夹，新建 category 时自动建文件夹和 bib；改 category 时文件跟着移动，删除的内容进 `Library/.trash/`。
- **Complete**：有 PDF 且至少有一张截图或一条笔记的条目算完整，否则卡片显示红色。`@misc`（网站、软件等）不计；也可手动标记为完整。

## 主要功能

快捷键写作“win / mac”：win 的 `Alt` 在 mac 上是 Option 键（`⌥`）。

| 功能 | 做法 |
|---|---|
| 保存在线 PDF | 在 Chrome 打开 PDF → 弹窗 → **Save this PDF**。自动读取 DOI / arXiv 补全 BibTeX，并建议 key；失败时粘贴 BibTeX。如已在库中，可关联到已有条目。 |
| 导入 .bib 文件 | 弹窗 → ＋ New entry → **＋ Import multiple entries from a .bib file…**。两种方式：**逐个确认**（推荐）：每条在 New entry 页打开，检查后保存或跳过，可顺便附 PDF，category 和 theme 沿用上一条；**一次性导入**：选一个 category 和 theme，重新生成 key 或保留文件里已是 Author-Year-Theme 格式的 key，像重复的条目默认不导入。 |
| 导入多篇 PDF | 弹窗 → ＋ New entry → **＋ Import multiple entries (.bib file or PDFs)…** → **Import PDFs**，在文件浏览器里一次选多篇 PDF。它们依次在 New entry 页打开：从 PDF 读出 DOI 或标题并查好元数据，你确认、选 category 和 theme 后保存；也可以关联到库里已有的条目，或跳过。 |
| 自动找 PDF | 没有 PDF 的条目（逐个导入 .bib、按 DOI 新建）在 New entry 页自动找**开放获取版本**（arXiv、Semantic Scholar、Unpaywall、OpenAlex），找到就直接用。BibTeX 没有 DOI 时按完全一致的标题查出 DOI，并在 BibTeX 框下提示是否换成该 DOI 的完整记录（或只加 DOI）。找不到能下载的版本时，点 **Open the publisher’s page**（或 **Open the free PDF**：有免费链接但网站拦了自动下载）在新标签页打开。在那里用你自己的权限登录后，点插件里红色的 **⬇ Save … PDF** 按钮，会打开一个新的 New entry 页，PDF 和 DOI、BibTeX 都已带上（逐个导入时，回原页面 Skip 这一条）；也可以自己下载后在下面选这个文件。出版社基本都有人机验证，所以不做自动下载。一次性导入时可勾选「导入后找开放获取 PDF」，逐篇补上（页面要开着）。Unpaywall 需要在 Settings 里填 Crossref email。 |
| 自动判断 category / theme | New entry 页（新建、导入 PDF、逐个导入 .bib）拿到标题后，拿它的标题、关键词、摘要和期刊跟库里已有条目比，最像的几条投票；另外看已有 theme / category 的名字是否出现在标题、关键词或摘要里（如标题有 support structure → Support-Structure；名字里的 3DP 算作 3D printing / additive manufacturing），这个名字要在库里站得住（库里含这个词组的条目大多在这个 theme 里）。结果明确时把 category（和 theme）填上并标**橙色**，上方提示依据（名字出现在哪里，或参照了哪几条）；判断不出来的仍用默认值（黄色，最近用过的 theme；逐个导入时沿用上一条）。你手动选过的不会被覆盖；先选了 category 时只在其中判断 theme。theme 分得很细，多数论文只判断出 category。 |
| 新增 category / theme | 在保存页的 category 下拉菜单选 **＋ New category…**；theme 直接输入新名称，保存时确认创建。 |
| 截图 | 在画廊点标题或图片，用内置阅读器打开 PDF，按 **✂ Snip**（`Alt+S` / `⌥S`）框选，保存为 200 DPI 图片，画廊实时更新。 |
| 笔记 | 卡片上的笔记图标，或阅读器中的 **✍ Take note**（`Alt+N` / `⌥N`）。存在条目的 `biji` 字段。 |
| 编辑条目 | 卡片上的 ✎，或阅读器中的 **✎ Edit**（`Alt+E` / `⌥E`）。可改 category、作者、年份、theme 和 BibTeX。 |
| 复制 BibTeX | 卡片上的 ⧉，或阅读器中的 `Alt+C` / `⌥C`。Shift 点击复制 LaTeX 编码版本。 |
| 总览 | Landing Page 顶部的 Overview：条目数、有 PDF 的（及总页数）、有 abstract 的、有笔记或截图的，加星、pending、incomplete、我的作品和各类型的数量，以及按年份的条目分布。 |
| 搜索与筛选 | 侧边栏搜索框（也搜 abstract 和笔记）；筛选开关可显示/隐藏不完整、我的作品、待定条目。 |
| 加星 | 条目、theme 和 category 都可以加星，加星的排在前面。category 的星在 Landing Page 的方块右上角和 All Entries 的标题前；顶部下拉菜单和插件弹窗里加星的 category 也排在前面，左边标 ★。存在 `Library/.starred-themes.json` 和 `Library/.starred-categories.json`。 |
| 深色模式 | 画廊左下角的圆形按钮，每点一次依次切换 **System**（默认，跟随系统）→ **Light** → **Dark**，图标显示当前模式。所有页面都跟着变：New entry、Import、PDF 阅读器、截图裁剪，以及插件的弹窗、Tools 和 Library clean up（选择记在本机服务里，`server/state/ui.json`）。 |
| 整理 | Tools → **Library clean up…**：左边是各类问题（未被 bib 引用的文件、多个 PDF、文件名不规范、缺文件、key 不规范、没有 abstract 等），右边逐项处理；打开页面时才检查。DOI 不合格的条目可以按标题在 Crossref 和 OpenAlex 里找候选，点一下就用。没有 abstract 的条目按 DOI 去 Crossref、OpenAlex、Semantic Scholar 查，查不到（或没有 DOI）就标 N/A。新建和导入条目时也会自动按 DOI 补 abstract。 |

## 向 AI 提问

像用 NotebookLM 一样，用自然语言问整个文献库，比如“如何做 multi-material 3D printing？”。AI 会先看目录（标题、theme、摘要、你的笔记），挑出相关论文，再搜全文、读原文，然后综合回答。每个说法都标出处 `[Key, p. N]`，附打开 PDF 对应页的链接，点开就在 BibGallery 阅读器里。用的是你自己的 Claude 或 ChatGPT 账号，不需要 API key。

**设置（每台电脑一次）**

确认服务在运行（插件弹窗左上角的圆点是绿色），然后在 Tools → Settings → **Ask AI about your library** 点按钮。一共四个途径，两个按钮：

- **Set up Claude**：接入 Claude Desktop 和 Claude Code CLI。
- **Set up ChatGPT**：接入 ChatGPT Desktop 和 Codex CLI（两者共用 `~/.codex/config.toml`）。

点完后下方会逐项说明接入了哪些途径（没装的会注明）；按钮旁显示当前状态，**Remove** 取消接入。改配置文件前先备份为 `.bak`。不用 Tools 页面也可以：`python server/mcp_setup.py --install claude` 或 `--install chatgpt`。

接入后都是**自动开启**：每次打开 App 或新开一个会话就会连上 BibGallery，不用手动开（接入后第一次要重启 App 或新开会话）。怎么确认已激活：

1. **Claude Desktop**：Settings → Developer，`bibgallery` 显示 running。Windows 上要从右下角托盘图标右键 Quit 再打开，只关窗口不算重启。新版 Windows Claude Desktop 实际读的配置在 `%LOCALAPPDATA%\Claude-Data\claude_*\claude_desktop_config.json`（较早的 MSIX 版在 `%LOCALAPPDATA%\Packages\Claude_*\LocalCache\Roaming\Claude\`），不是 `%APPDATA%\Claude`；Set up Claude 会写到它实际读的位置。

2. **Claude Code CLI**：会话里输入 `/mcp`，`bibgallery` 显示 connected。
3. **ChatGPT Desktop**：Settings → Plugins → MCPs，`bibgallery` 为开启状态。
4. **Codex CLI**：会话里输入 `/mcp`，列出 `bibgallery` 和它的工具。

**怎么问**

- 直接提问，不用想关键词：“木材双层结构怎么靠湿度变形？”、“Self-Forming 里有哪些 4D 打印方法，各有什么优缺点？”。
- 可以限定范围：“只看 Additive-Manufacturing 里 starred 的论文”、“只用 Multi-Material-3DP 这个 theme”。
- 可以问单篇：“总结 Cheng-2024-Self-Morphing 的方法和实验”、“这篇第 5 页的图说明了什么？”。
- 可以追问、比较、让它列表或写综述段落。中文问就用中文回答。
- 第一次提问时，工具可能会请你允许使用 `bibgallery` 的工具，允许即可（可以选“总是允许”）。
- Tools → Settings → Ask AI 下的 **Tips: what to ask** 有中英文的提问示例。

**让 AI 添加和整理文献**

同一个接入也能写入文献库：

- **批量归类导入**：把 .bib 文件（或一串 DOI、论文列表）交给 AI，说“把这些论文加进我的文献库，各自放到合适的 category 和 theme”。它会先看已有的 category 和 theme（每个附几个例题），尽量放进已有的；都不合适时才新建（名字和现有的一样用 Hyphenated-Title-Case）。批量添加或新建分类前，它会先列出方案（论文 → category / theme）等你确认。key 自动生成为 Author-Year-Theme；看起来库里已有的（DOI 或标题相同）会跳过并告诉你。
- **批量导入 PDF**：在 Import 页选多个 PDF 时要逐篇确认分类和主题；想省事就告诉 AI PDF 在哪个文件夹，说“把 ~/Downloads/papers 里的 PDF 导入我的库，放进合适的分类和主题，并清理好”。
- **找开放获取 PDF**：没 PDF 的条目，AI 可以让它自己去找免费版本（arXiv、Semantic Scholar、Unpaywall、OpenAlex）并挂上。
- **挂 PDF**：给本机文件路径（如 `~/Downloads/xxx.pdf`，复制进库，原文件不动）或直接下载链接（如 arXiv 的 `https://arxiv.org/pdf/<id>`）。按 `<key> <Title>.pdf` 存进条目所在 category 的文件夹，全文索引自动跟上。已有 PDF 的条目默认不替换，你要求时才替换（旧的进 `.trash`）。付费墙的链接下载不到，AI 会请你先在浏览器下载再给路径。
- **修改已有条目**：改 BibTeX 字段（空值即删除该字段）、换 theme（key 随之改变，文件一起改名；论文里引用了旧 key 要自己改）、直接改 key（须符合 `Author-Year-Theme[-n]`，不分大小写不能重名，文件一起改名）、移到别的 category（文件一起移动）、改类型。`file`、`star`、笔记等 BibGallery 自己的字段不能当普通字段改。
- **笔记**：AI 能读（查看条目时笔记带编号）、添加、改写或删除某一条（按编号，改成空即删除）。笔记是你自己写的，AI 只在你要求时才改或删，并给你看新内容。
- **key 规则**：AI 知道 key 的规则（第一作者姓、年份、theme，见上文）。查看或修改条目时，它会说明 key 是否与 bib 一致（比如作者或年份改过之后），需要时提议新 key；只在你要求时才改，并告诉你旧 key → 新 key。
- BibTeX 按原样写入，不做清理；之后照常在 BibGallery 里清理。
- 只有写入方那台机器能写；只读的机器上 AI 会收到“Read-only”的提示。

**说明**

- **范围**：所有 category 中有 PDF 的条目都自动建全文索引；没有 PDF 的条目也在目录里（标题、摘要、笔记）。
- **自动更新**：导入、替换、改名、移动、删除 PDF 后，索引在后台自动更新，只重新处理变化的文件。
- **存放位置**：分两层。
  - **文本快照**（在库文件夹里，多台机器共用）：`Library/.fulltext/`，每篇一个压缩文件，存这篇 PDF 每页的文字（全库约 22 MB）。只有写入方抓取 PDF、写快照；其他机器直接读快照，不再抓取。
  - **搜索索引**（每台机器各一份，不放在库里）：mac `~/Library/Application Support/BibGallery/`，win `%LOCALAPPDATA%\BibGallery\`。由快照建立，新电脑上第一次运行时自动建好（约十几秒）。SQLite 文件不适合放在同步或网络位置，所以分开放。
  - 只读的机器刚同步到新 PDF、快照还没到时，会先等最多 5 分钟；还没到就自己抓这一篇。
  - 两层都可以删：快照删了由写入方重新抓取，索引删了自动重建。
- **限制**：扫描版 PDF 没有文字层，读不到正文。ChatGPT 网页版和手机 App 连不了本机的文献库，请用 ChatGPT Desktop 或 Codex CLI。服务没运行时，AI 会提示连不上。
- **原理**：`server/mcp_server.py` 是一个 MCP server，由 AI App 启动，再向本地服务查询目录和全文。只用 Python 标准库，mac 和 win 通用。

## 文件夹结构

```
server/                    本地服务
extension/                 Chrome 插件
```

以下是每个人自己的内容，在 `.gitignore` 里，不进 git：

```
Library/<Category>/        你的库：<Category>.bib + PDF + 截图（默认位置，可在 settings.json 的 library_dir 修改）
Library/.fulltext/         向 AI 提问用的文本快照（自动生成）
server/settings.json       个人设置（自动生成）
server/state/              bib 备份等运行数据
_html/                     离线静态画廊（默认不生成；在 Tools → Maintenance 打开后每次改动自动更新）
<name>.bib, <name>_latex.bib  合并导出（自动生成，并复制到各导出目标；名字在 Tools → Settings → Bib name 设置，默认 library）
```
