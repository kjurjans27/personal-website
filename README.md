# Katrina Jurjans website

**To edit the site**, sign in at [app.pagescms.org](https://app.pagescms.org) with GitHub and open this project. Everything you need is there: Paintings, Artistic research, About, CV and Settings. After you save, the website updates by itself, usually within a few minutes.

**To choose background colours**, open your website address with `/#colours` at the end. Every painting is shown with ten numbered colours. Pick the same number in the editor, or paste your own colour code.

**If the site didn't update**, open the **Actions** tab above. A green tick means it published. A yellow note says what was skipped, such as an image that couldn't be found.

## What's in here
| Folder or file | What it is |
|---|---|
| `content/` | The words: paintings, research, about, CV, settings |
| `uploads/` | Your original image files (anyone can see these) |
| `template.html` | The design |
| `build.py` | Turns the content into the website, makes web-sized images and finds the ten colours |
| `.pages.yml` | The editing forms |
| `.github/workflows/publish.yml` | Publishes the site after each save |
