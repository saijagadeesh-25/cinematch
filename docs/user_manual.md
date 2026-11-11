# CineMatch - User Manual

CineMatch suggests movies you are likely to enjoy, and lets you find movies by describing them
in your own words. You don't need any technical knowledge to use it: everything happens in your
web browser.

This manual is for people **using** the app. Installing and running it is covered in the
[operations guide](operations_guide.md).

**Contents**
1. Opening CineMatch
2. Creating your profile
3. Rating movies
4. Getting recommendations
5. Discovering movies by description
6. Checking and changing your ratings
7. Signing in again and signing out
8. Privacy
9. If something goes wrong
10. Common questions

---

## 1. Opening CineMatch

Open your web browser (Chrome, Firefox or Edge) and go to **http://localhost:8501**.

You will see the welcome page. The panel on the left (the **sidebar**) is where you create a
profile or sign in, and where you move between pages.

![Welcome page](images/01_welcome.png)

A green **"All services running"** box at the top of the sidebar means everything is working.

---

## 2. Creating your profile

You need a profile so CineMatch can learn what you like. It takes less than a minute.

1. In the sidebar, under **Start here**, click the **New** tab.
2. Type your name.
3. Choose a **PIN** of 4 to 12 digits (numbers only) and type it again in **Repeat PIN**.
4. Leave **Remember me on this device** ticked if this is your own computer.
5. Click **Create profile**.

![Creating a profile](images/02_new_profile.png)

A green message shows your **profile number** (for example 10000003).
**Write it down.** You need the profile number and your PIN to sign in on another device.

![Profile created, with the profile number](images/03_profile_created.png)

> **Just looking?** You can try the *Discover* page without a profile. The **MovieLens** tab
> loads a sample user from the movie database, so you can see recommendations for someone who
> has rated many movies.

---

## 3. Rating movies

CineMatch learns your taste from your ratings. **Five ratings are enough to start.**

1. Click **⭐ Rate movies** in the sidebar.
2. Find a movie you have seen. Popular movies are shown first; you can also type part of a
   title in **Search by title** or choose a **Genre**.
3. Click **☆ Rate** under the movie.
4. Move the slider to your rating (½ star to 5 stars) and click **Save rating**.

![Rating a movie](images/04_rate_movie.png)

A rated movie shows your stars in green ("you: 4★"). The sidebar shows your average rating
and your favourite genres once you have rated a few movies.

![Movies after rating](images/05_rated.png)

**Tip:** rate movies you disliked too. A low rating helps as much as a high one.

---

## 4. Getting recommendations

Click **🎯 Recommendations** in the sidebar.

![Recommendations](images/06_recommendations.png)

The blue note at the top tells you why you got these movies:

| Note | What it means |
|---|---|
| 🔥 *Popular, highly rated movies - rate a few movies to personalise these.* | You haven't rated enough movies yet, so you see well-liked movies. |
| ✨ *Personalised from the 5 movies you rated.* (the number changes) | The list is based on your ratings in this app. |
| 🎯 *Personalised from your full rating history.* | A MovieLens sample user with a long history. |

Each movie card shows:
- the title, year and genres,
- the average rating and how many people rated it,
- 🔥 how many people rated it in the last 4 weeks (when it is popular right now),
- **☆ Rate** to rate it, and **More like this** to find similar movies.

You can show 10, 20 or 30 movies with the menu at the top. **↻ Refresh** loads the list again.
Every new rating changes your recommendations straight away. Movies you have already rated are
never recommended again.

---

## 5. Discovering movies by description

Click **🔎 Discover**. Describe the kind of movie you are in the mood for, in normal words, and
press **Enter**. For example: *"a heist that goes wrong"* or *"a dog trying to get home"*. You
can also click one of the example buttons.

![Discover](images/07_discover.png)

CineMatch looks at the story, genres and title of every movie and shows the closest matches.
The green "80% match" label shows how close each movie is to your description. You can narrow
the results by **Genre** and **Released between** years.

Click **More like this** on any movie to see movies with a similar story. **← Back to search**
returns to your results.

![More like this](images/08_more_like_this.png)

Discover works without a profile.

---

## 6. Checking and changing your ratings

- **See all your ratings:** click **📋 My ratings**. Click **Remove** next to a rating you
  didn't mean.
- **Change a rating:** find the movie on any page, click **★ 4 · change** under it, move the
  slider and click **Save rating**.

![My ratings](images/09_my_ratings.png)

---

## 7. Signing in again and signing out

**Sign in** (on a new device, or after signing out):
1. In the sidebar, click the **Sign in** tab.
2. Type your **profile number** and **PIN**.
3. Click **Sign in**.

![Sign in](images/10_sign_in.png)

If you ticked *Remember me*, this browser keeps you signed in for 30 days.

**Sign out:** click **Sign out** in the sidebar. Always do this on a shared computer.

---

## 8. Privacy

- Your profile and ratings are **private**. Nobody else can see or change them, and no page
  shows a list of other people's profiles.
- Your PIN is never stored as you typed it; CineMatch only keeps a scrambled version that
  cannot be turned back into the PIN.
- After **5 wrong PINs** in a row, the profile is locked for **5 minutes**, to stop someone
  guessing it.
- Everything runs on this computer. Nothing is sent to the internet except loading movie
  posters.

---

## 9. If something goes wrong

| What you see | What to do |
|---|---|
| A red **"Backend offline"** box in the sidebar | CineMatch is not running. Ask the person who runs it to start it. |
| A yellow **"Recommendations degraded"** box | Recommendations are briefly unavailable. Search, ratings and Discover still work. Try again in a minute. |
| A red message on a page | That part is briefly unavailable; the rest of the app keeps working. Click **↻ Refresh** or try again later. |
| **"Wrong profile number or PIN"** | Check both. After 5 wrong tries, wait 5 minutes. |
| **"Your session has expired - please sign in again"** | Sign in again with your profile number and PIN. |
| A movie has no poster | Some movies have no poster in the database; a coloured tile with the title is shown instead. |
| Discover finds nothing | Use fewer filters, or describe the movie differently. |

---

## 10. Common questions

**I forgot my profile number.** It was shown when you created the profile. If you ticked
*Remember me*, it is also shown in the sidebar under your name ("Profile #...") on that browser.

**I forgot my PIN.** For your privacy the PIN cannot be shown or reset from the app. Create a
new profile, or ask the person who runs CineMatch.

**Why do I only see popular movies?** You need at least 5 ratings for personal picks. The box at
the top of *Recommendations* shows how many more you need.

**Why did my recommendations change?** They update every time you rate a movie. CineMatch's
model is also improved from time to time with newer data.

**What is the Pipeline console page?** A technical page for the people running CineMatch. You
don't need it.

**Is there help inside the app?** Yes: click **❓ Help** in the sidebar.
