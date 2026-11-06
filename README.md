# Git & GitHub Cheatsheet

Quick reference for Customer Research project which will help us to orient in GitHub.

## One-time setup

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

Use the same email as on your GitHub account. The repo owner must add the others as collaborators (Repo → Settings → Collaborators).

## Get the project

```bash
cd <into the folder where you want to work on the project>
git clone https://github.com/kovarski-c/CustomerResearch.git
cd CustomerResearch
```

Do this once. Afterwards just `git pull`.

## Daily workflow

```bash
git pull                          # get the latest changes (always first!)

# ...edit files...

git status                        # what changed?
git add .                  # stage a file (or `git add file.py` for certain file)
git commit -m "Short description of the change"
git push                          # send it to GitHub
```

## Branches

Use a branch when you work on something bigger, so you don't break the others' code.

```bash
git switch -c my-branch          # create and switch to a new branch
git push -u origin my-branch     # first push of the branch
git push                          # later pushes

git switch main                   # go back to main
git switch my-branch             # go to an existing branch
git branch                        # list local branches
```

Merging a finished branch into `main`:

```bash
git switch main
git pull
git merge my-feature
git push
git branch -d my-feature          # delete the merged branch
```

Getting a branch a teammate pushed:

```bash
git fetch
git switch their-branch
```

## Useful

```bash
git log --oneline                 # history
git diff                          # unstaged changes
git stash / git stash pop         # put changes aside / bring them back
```