# Titanic dataset snapshot

The tutorial uses the 891 labeled rows in the training file from the
[Titanic competition](https://www.kaggle.com/competitions/titanic/data).
It downloads the existing MLJAR example mirror, pinned to a commit:

- [Training CSV](https://raw.githubusercontent.com/pplonski/datasets-for-start/b34b7f862500436ed3e0a7f4ff4feb822867af96/Titanic/train.csv)
- Source commit: `b34b7f862500436ed3e0a7f4ff4feb822867af96`
- SHA-256: `7d118fef8b6ccf7f81111877bc388536f7b1e498a655e3d649d19aaa010e9f6f`
- Size: 61,194 bytes; 891 rows, 12 columns.

On 3 December 2026, we compared all rows of `Survived`, `Pclass`, `Sex`, `Age`,
`SibSp`, `Parch`, `Fare`, and `Embarked` with the corresponding lowercase columns
in [Seaborn's pinned Titanic CSV](https://raw.githubusercontent.com/mwaskom/seaborn-data/a29a0141d20e156043ec257a64c8de3b3a03fd6e/titanic.csv).
All eight columns matched, including missing values. That snapshot's SHA-256 is
`81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2`.
[Seaborn identifies Kaggle as its source](https://github.com/mwaskom/seaborn-data#data-sources).
This is a cross-check of distributed training data, not an independent review
of historical passenger records. See the source terms before redistributing data.

There are 549 non-survivors and 342 survivors. The selected inputs have 177
missing ages and two missing embarkation ports. These are handled within the
model's training preprocessing, rather than filled using test-set statistics.
There are 681 distinct normalized ticket strings. Passenger IDs identify rows;
tickets define split groups. Names and cabin codes are not model inputs.

The fixed held-out split contains 179 passengers from ticket groups excluded
from training. Three internal validation folds also keep tickets together.
Relatives with different tickets may still cross these boundaries. This split
measures performance on the withheld part of this source sample; it does not
establish performance for other historical records, future events, or decisions.

Only this labeled training file is used. The former tutorial's separately hosted
`test_with_Survived.csv` is not used for training or evaluation. No Kaggle test
labels or leaderboard score are claimed.
