# SDSU Study Spot Finder

Static site for the CS578 project. No build step.

## Run locally
    python -m http.server 8000
then open http://localhost:8000

## Put it on GitHub Pages
1. Make a new repo (e.g. `study-spot-finder`) and upload `index.html` and the `img/` folder.
2. Repo > Settings > Pages > Source: "Deploy from a branch", Branch: `main`, folder `/ (root)`. Save.
3. After a minute it's live at `https://<your-username>.github.io/study-spot-finder/`.
