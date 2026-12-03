| backend             |   parse() ms/text |   disambiguation median ms |   p95 ms |
|---------------------|-------------------|----------------------------|----------|
| tfidf (today)       |              1.49 |                       1.32 |     2.09 |
| potion-static+synth |              0.73 |                       0.09 |     0.29 |
| ft-bge-small-int8   |              2.15 |                       4.75 |    12.4  |
| ft-bge-small (fp32) |              3.25 |                       9.71 |    24.75 |
