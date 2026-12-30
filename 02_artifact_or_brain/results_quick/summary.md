# Artifact or brain?

10 subjects, broadband 1-75 Hz. Average ICA components removed: 1.9 eye, 4.8 muscle.

| Input | Split | Accuracy | 95% CI |
|---|---|---|---|
| raw | within_person | 56.0% | 48.9% to 65.6% |
| raw | unseen_people | 54.2% | 50.7% to 58.2% |
| cleaned | within_person | 57.8% | 49.3% to 67.3% |
| cleaned | unseen_people | 51.3% | 49.3% to 53.1% |
| removed_power | within_person | 52.9% | 49.8% to 56.2% |
| removed_power | unseen_people | 50.7% | 49.3% to 51.8% |
| removed_timecourse | within_person | 72.4% | 62.2% to 81.3% |
| removed_timecourse | unseen_people | 72.4% | 62.0% to 82.7% |
| frontal_timecourse | within_person | 78.7% | 72.2% to 84.4% |
| frontal_timecourse | unseen_people | 81.1% | 74.9% to 87.3% |

## Reading it
- within_person: cleaning changed accuracy by +1.8 points (drop raw minus cleaned: 95% CI -8.9 to 4.9).
  - power in the removed artifact signal: not clearly above chance.
  - the time course of the removed signal (frontal channels): above chance.
  - the raw frontal time course: above chance.
- unseen_people: cleaning changed accuracy by -2.9 points (drop raw minus cleaned: 95% CI -1.3 to 7.8).
  - power in the removed artifact signal: not clearly above chance.
  - the time course of the removed signal (frontal channels): above chance.
  - the raw frontal time course: above chance.

ICA is imperfect: the removed signal can contain some brain activity, and cleaned data can keep some artifact. Power features ignore the sign of a voltage, so left and right gaze can look identical to them; the time-course rows are the test for gaze direction. Frontal channels also pick up frontal brain activity. The task shows a target on the left or right of the screen, so gaze shifts are a plausible confound.
