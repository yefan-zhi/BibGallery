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