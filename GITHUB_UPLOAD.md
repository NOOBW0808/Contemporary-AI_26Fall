# 上传到GitHub

`https://github.com/NOOBW0808` 是个人主页。请先在 https://github.com/new 创建名为 **Image-Classification** 的空仓库，不勾选自动生成README、.gitignore或License，然后执行下面的PowerShell命令。GitHub仓库名不能包含空格，因此使用 `Image-Classification`；README中的项目标题显示为“Image Classification”。

```powershell
# 先进入本地model_1.2目录
git init -b main
git add .
git status --short
git commit -m "Initial commit: CIFAR-10 CNN model 1.2"
git remote add origin https://github.com/NOOBW0808/Image-Classification.git
git push -u origin main
```

使用Git Credential Manager或浏览器完成GitHub认证。如Git提示缺少提交身份，先填写真实信息，再重新commit：

```powershell
git config user.name "NOOBW0808"
git config user.email "填写GitHub验证邮箱或GitHub提供的noreply邮箱"
```

如果本地已存在origin，先检查，必要时修改URL，不重复执行remote add：

```powershell
git remote -v
git remote set-url origin https://github.com/NOOBW0808/Image-Classification.git
```

后续更新：

```powershell
git add .
git diff --cached --stat
git commit -m "Update model 1.2"
git push
```

`.gitignore`排除数据、虚拟环境、权重、生成图集，保留代码、说明、测试及 `docs/reference_run/` 的轻量记录。推送前用git status检查提交清单。训练权重后续可通过GitHub Releases单独分享。本次整理不包含创建远程仓库或实际推送。
