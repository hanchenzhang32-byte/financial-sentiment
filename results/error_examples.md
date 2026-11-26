# Error examples: FinBERT (finbert_seed1)

81 errors out of 721 test sentences.

Error counts by type (simple keyword rules, a sentence gets the first matching type):

- other: 48
- numbers / change in a figure: 14
- business event (order, deal, investment): positive or just neutral?: 12
- mixed news (good and bad in one sentence): 6
- negation: 1

Error rate by annotator agreement:

- 50% agreement: 32 errors / 92 sentences (34.8%)
- 66% agreement: 24 errors / 113 sentences (21.2%)
- 75% agreement: 15 errors / 178 sentences (8.4%)
- 100% agreement: 10 errors / 338 sentences (3.0%)

## business event (order, deal, investment): positive or just neutral?

| Sentence | True | Predicted | Confidence | Agreement |
|---|---|---|---|---|
| Pearl Plaza LLC , the joint venture of SRV and Shanghai Industrial Investment Holdings Co Ltd , has concluded the investment decision on construction of the first phase of the shopping center in Saint Petersburg , Russia . | positive | neutral | 0.926 | 66% |
| Etteplan targets to employ at least 20 people in Borl+ñnge . | positive | neutral | 0.925 | 66% |
| Nokia Corp of Finland Tuesday said it has received a unified device managment contract with Finnish operator Elisa Oyj . | neutral | positive | 0.918 | 50% |
| Because expenditures must be justified to pass budget approval hurdles , we believe our RoP model can help make it easier for IT and IT security practitioners to make the business case for acquiring enabling security technologies and related control activities . | neutral | positive | 0.869 | 75% |
| Lemminkainen Oyj said that it has signed credit agreements with Nordea Bank STO : NDA , Pohjola Bank HEL : POH1S , Sampo Bank HEL : SAMAS and Svenska Handelsbanken STO : SHB A . | neutral | positive | 0.848 | 50% |

## mixed news (good and bad in one sentence)

| Sentence | True | Predicted | Confidence | Agreement |
|---|---|---|---|---|
| Operating profit for the six-month period decreased from EUR111 .9 m , while sales increased from EUR1 ,275 m , as compared to the corresponding period in 2006 . | neutral | negative | 0.975 | 66% |
| Finnish power supply solutions and systems provider Efore Oyj said its net loss widened to 3.2 mln euro $ 4.2 mln for the first quarter of fiscal 2006-2007 ending October 31 , 2007 from 900,000 euro $ 1.2 mln for the same period of fiscal 2005-06 . | negative | positive | 0.968 | 100% |
| Sales in local currencies decreased by 0.5 percent while the number of subscribers rose by 12.7 million to a total of 147.6 million at the end of fourth quarter , the company said . | neutral | negative | 0.929 | 75% |
| - Among other Finnish shares traded in the US , Stora Enso closed 0.33 pct lower at 12.11 eur , UPM-Kymmene was up 0.28 pct at 18.10 eur , and Metso was down 0.13 pct at 31.06 eur . | neutral | negative | 0.884 | 66% |
| However , the suspect stole his burgundy Nissan Altima . | negative | neutral | 0.782 | 50% |

## negation

| Sentence | True | Predicted | Confidence | Agreement |
|---|---|---|---|---|
| The new location is n't the only change Wellmont has in store for its air transport service . | neutral | positive | 0.535 | 100% |

## numbers / change in a figure

| Sentence | True | Predicted | Confidence | Agreement |
|---|---|---|---|---|
| Among paper issues , Stora Enso R was little changed -- up 0.08 pct at 12.03 eur , UPM-Kymmene was 0.48 pct higher at 18.77 eur and M-real B added 0.50 pct to 3.99 eur . | neutral | positive | 0.967 | 50% |
| MILAN ( AFX ) - The Italian shipping group Grimaldi has increased its stake in the Finnish company Finnlines to 35.4 pct from the 30.5 pct held in June , according to news agency ANSA . | neutral | positive | 0.964 | 66% |
| Deliveries are to start later in 2010 , and the volume will increase in the years 2011-2012 . | neutral | positive | 0.914 | 50% |
| Nyrstar has also agreed to supply to Talvivaara up to 150,000 tonnes of sulphuric acid per annum for use in Talvivaara 's leaching process during the period of supply of the zinc in concentrate . | positive | neutral | 0.844 | 75% |
| The executive group will participate in the adjustments with a fixed-term 5 % salary cut . | positive | neutral | 0.814 | 50% |

## other

| Sentence | True | Predicted | Confidence | Agreement |
|---|---|---|---|---|
| The board further said the company omitted to tender for a substantial part of the works and as such they had rightfully been found non-responsive by the evaluation team . | neutral | negative | 0.931 | 75% |
| The terms of the aforementioned funding are considerably below the Bank 's current CDS levels in the market and have a maturity ranging from 1 to 7.5 years . | negative | neutral | 0.916 | 50% |
| Three students from Universiti Sains Malaysia have won a study trip to Helsinki . | neutral | positive | 0.9 | 66% |
| In addition , Lehdentekijat Oy will start producing a new membership magazine , Viisas Raha ( Wise Money ) for the Association . | positive | neutral | 0.892 | 50% |
| As a domestic business , Best-In is already close to Finnish dog owners . | positive | neutral | 0.886 | 66% |
