---
date: "2026-12-21"
lastmod: "2026-12-21"
author: "Diego Scarabelli"
title: "Puzzles: Logic Games from Age 4 to Adult"
description: "A free puzzle app with ten levels, from shape games for preschoolers to Mensa-style matrices for adults, inspired by gifted-program tests and math contests."
comments: true
categories:
- education
tags:
- puzzles
- logic
- kids
- javascript
---

<!--more-->

## Why this exists

I was looking for short, fun logic puzzles for my kids: a few minutes of practice to exercise their brains, the way a little balance training exercises the body. I could not find anything simple to use, so I built it. Here it is.

Play it below, or [open it full screen](/posts/puzzles/app/), which works best on a tablet.

{{< app src="/posts/puzzles/app/" title="Puzzles app" height="760" message="nsl-puzzles-height" scroll="nsl-puzzles-scroll" >}}

## How to play

1. Pick the puzzle types you want: one, a few, whole families, or all of them.
2. Pick a level from 1 to 10. Levels 1 to 3 suit ages 4 to 6, levels 4 and 5 ages 7 to 9, levels 6 and 7 ages 10 to 13, levels 8 and 9 teens and adults, and level 10 is for experts.
3. Pick a mode. **Free play** keeps going until you stop, and you can change the type or the level at any question. **Set of 10** locks the settings for a round of ten.
4. Tap an answer, then Check. A wrong answer gives you a hint and another try. After the last try, the app shows the right answer and explains it.

There are no accounts. Your score stays in your own browser, and the reset link on the summary screen clears it.

## What is inside

There are 91 puzzle types in nine families:

1. **Shapes in space**: turned shapes, mirror images, paper folding, cube nets, block buildings, overlays, and pieces that fit together.
2. **Patterns and series**: color patterns, number and letter series, pictures that change step by step, and rule machines.
3. **Grids and rules**: picture grids in the style of [Raven's matrices](https://en.wikipedia.org/wiki/Raven%27s_Progressive_Matrices), number grids and analogies.
4. **Odd one out**: find the picture that does not belong, the one that follows a group's rule, or the card that completes a set.
5. **Numbers**: shape equations, balance scales, counting, dice, clocks, coins, letter sums and story sums.
6. **Pencil puzzles**: number paths, pyramids, math cages, Fillomino, rectangles, galaxies and other grid puzzles.
7. **Paths and robots**: mazes, robot programs, shortest routes, and counting paths.
8. **Computing**: machines, codes, stacks, sorting, flow charts and games, in the spirit of computer science puzzles.
9. **Logic**: who stands where, mini sudoku, logic grids, truth tellers and liars, and code breaking.

The ideas come from the question types of the [CogAT](https://www.riversideinsights.com/c/shop-all) and [NNAT](https://www.pearsonassessments.com/store/en/usd/p/100001822.html) ability tests, the [Math Kangaroo](https://mathkangaroo.org/) contest, [Beast Academy](https://beastacademy.com/) puzzles and the [Bebras](https://www.bebras.org/) computational thinking challenge. Every puzzle in the app is new: none is copied from those sources.

## How the puzzles are made

The app has no puzzle bank. Each type is a small program that builds a new puzzle from a random number and the level, so the supply never runs out, and the same number always rebuilds the same puzzle. The level sets the knobs: how big the shape is, how many rules combine, how close the wrong answers are.

Two rules keep the puzzles fair:

1. **Exactly one right answer.** For each type, a solver checks the answer: it unfolds the paper, runs the robot program, or tries every order of the animals. Automated tests build thousands of puzzles at every level and fail if any has zero or two right answers.
2. **Wrong answers come from real mistakes.** A wrong option is the shape flipped instead of turned, the robot that missed its last step, or the series that repeated the last jump. This is also where the hints come from. For the picture grids, the wrong options follow a method from ability-test research, so you can't find the answer by picking the option that looks most like the others.

The app is plain HTML and JavaScript, with no server and no tracking beyond the page counter the rest of this blog uses.

&nbsp;

---
