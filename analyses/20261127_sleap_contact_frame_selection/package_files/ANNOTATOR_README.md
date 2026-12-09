# Contact-scene labelling, batch set `__SET__`

__SUMMARY__, chosen where the current 3-node model and
the 3D tracking break down: fish in contact or hiding each other, fish in a corner or
at the water surface, duplicated or missing detections. A *moment* is one instant seen
by the three cameras. The labels train the next SLEAP model.

```text
final/__SET___batch0N_n150.pkg.slp     one package per batch, frames embedded
final/__SET___label_notes.csv          one row per moment, for cases you cannot decide
edits/                                 put the finished packages here
qc/                                    a few moments drawn with the model's detections
```

When a set has more than one batch, every batch contains moments of every recording,
so one finished batch is already useful. Do batch 1 first.

## Start

1. Set up the annotator once, as described in
   `annotations/multiview_annotator_3node/README.md` (it copies itself to
   `%USERPROFILE%\medaka_annotator_3node` and installs its own Python environment).
   Away from the share, copy that folder and this one to the PC first.
2. Check the paths, then start:

   ```bat
   run_contact_batch.bat 1 check
   run_contact_batch.bat 1
   ```

   The annotator is looked up in `%USERPROFILE%\medaka_annotator_3node`; set the
   environment variable `MEDAKA_ANNOTATOR` if it is somewhere else. Edits are written to
   `%USERPROFILE%\medaka___SET___edits\` on the local disk.

`Ctrl+S` is a quick save and is what the annotator resumes from next time. Save often.
`Ctrl+Shift+S` writes `__SET___batch0N_edits_full.pkg.slp`: **that is the file to send
back** (copy it into `edits/`). Hotkeys are listed in the annotator's README.

## What you see

The coloured instances are the current model's detections, not labels. In these scenes
they are often wrong: one instance drawn across two fish, several instances on one
fish, a fish with no instance, an instance on a reflection. Nothing has been corrected
for you, and a seed you leave untouched is saved as a label.

## What to do in each moment

Work through all three views of a moment before moving on.

1. **Every fish gets exactly one instance in every view** (mouth, pectoral, tail), as in
   the existing labels: three instances per view. Add the missing ones with `I` (click
   mouth, then tail, then drag the pectoral into place). `F` pairs the fish across
   the three views and proposes the points a fish lacks in one view from the other two;
   it never deletes an instance, and `Ctrl+Z` undoes it. If the annotator asks which
   fish a new instance is, any choice is fine: press `F` afterwards. When `F` says
   **CHECK THE IDs**, two pairings fit almost equally well: look at the colours in all
   three views, and if one view is wrong, Ctrl + right-click a point there and choose
   **Swap ID in this view only**. The saved file keeps each view's instances but not
   which fish they are, so the IDs matter only while you work (for `F` and the coloured
   error rings); an ID left wrong in a finished moment does not change what is saved. A few view-frames arrive with no
   instance at all; a view left that way is not written to the saved file.
2. **Delete instances that are not a fish**: duplicates on the same animal, reflections
   at the walls, the surface or the floor (Ctrl + right-click, delete instance).
3. **Move every node onto the animal.** Node positions follow the existing labels; the
   detections on a clearly visible, isolated fish show where each node belongs.
   `pectoral` is the centre point between the left and right pectoral fins.
4. **A node you cannot see** (behind another fish, behind the frame of the tank) is
   placed where it must be, using the other views, and marked hidden with a right
   click. Do not leave it at a guessed position marked visible.
5. **If you cannot decide** which fish is which, or where a fish is, even with the three
   views: leave your best attempt, set `undecidable` to `1` for that moment in
   `__SET___label_notes.csv` and write one line about why. Those moments are kept
   out of training rather than guessed.

Please also fill `reviewer` and `date` in the notes file for the batch, and send the
notes file back with the package.

## Size of the job

150 moments x 3 views per batch. These are harder than the earlier passes, where every
fish already had mouth and tail; expect more time per moment. If a batch turns out to
be too long for the time available, stop at any point and send the full save: the
moments are in recording order and unfinished ones can be identified from the notes
file (leave `done` empty for them).
