# Python environment (venv)
RECOMMENDED.

A virtual environment (`venv`) is an isolated folder with its own Python packages, so the project's libraries don't mix with other projects or your system Python. Everyone creates their own; it is not shared through Git.

```bash
cd <into the folder where you want to work on the project>
python -m venv .venv              # create it (once, in the project folder)

.venv\Scripts\activate            # activate on Windows
source .venv/bin/activate         # activate on macOS / Linux

deactivate                        # leave the environment
```

When active, your terminal shows `(.venv)` at the start of the line. Activate it every time you open a new terminal to work on the project.

## Install the libraries

With the venv active:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

(`sklearn` in the imports is installed under the name `scikit-learn`.)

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
git clone https://github.com/kovarski-c/CustomerResearch.git
cd CustomerResearch
```

Do this once. Afterwards just `git pull`.

## Daily workflow

```bash
git pull                          # get the latest changes (always first!)

# ...edit files...

git status                        # what changed?
git add .                         # stage everything (or `git add file.py` for a certain file)
git commit -m "Short description of the change"
git push                          # send it to GitHub
```

<details>
<summary><h2>Branches</h2></summary>

Use a branch when you work on something bigger, so you don't break the others' code.

```bash
git switch -c my-branch           # create and switch to a new branch
git push -u origin my-branch      # first push of the branch
git push                          # later pushes

git switch main                   # go back to main
git switch my-branch              # go to an existing branch
git branch                        # list local branches
```

Merging a finished branch into `main`:

```bash
git switch main
git pull
git merge my-branch
git push
git branch -d my-branch           # delete the merged branch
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
</details>

## Run the code

Make sure you are in the project folder and the venv is active (you see `(.venv)` at the start of the line), then:

```bash
python3 customer_research.py      # macOS / Linux
python customer_research.py       # Windows
```

The script is the canonical analysis (k = 3 segmentation). It prints numbered sections to the
console, saves figures to `results/figures/` and tables to `results/tables/`.

- `EXPLANATION.md` - every method and result explained in plain English (start here!).
- `presentation/` - the talk (`customer_research_vmm.pptx`, speaker notes included) and its
  generator `make_pptx.py` - edit the script and re-run to change slides (see `presentation/README.md`).
- `GOALS.md` - assignment goals + which output answers what. `checklist.md` - oral-exam prep.
- `archive/` - superseded versions (v1 basic script, Meiirim's k = 5 notebook + its figures,
  first results). Reference only, nothing there is used.
