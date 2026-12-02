Example data for FreeFM Lab (https://shoelim.github.io/freefm-lab/)
Each folder has train.txt and test.txt: rows = time steps, columns = variables, whitespace separated.
The first line, starting with #, names the columns.
Upload both files; FreeFM forecasts as many steps as test.txt has rows.
"Delays" = the app's default: exactly what the app's "Suggest delays" button returns for that data, i.e. the setting
with the lowest CRPS averaged over three backtest windows at the end of train.txt, each as long as the forecast
(up to 200 steps), trying both delays one row apart and, when train.txt shows a cycle, delays spaced across it;
test.txt is never used. For speed, Suggest compares settings with 20 Euler steps per forecast step; the forecast
itself uses 100. Close calls are noted: with few windows, near-equal settings can swap places.

Forecast lengths. Four examples forecast one natural cycle: taxi 24 hours, El Nino 12 months, sunspots 11 years,
Beijing 7 days. We chose this rule after seeing that FreeFM's accuracy falls off over longer forecasts, so it favours
FreeFM. The test files are the first rows of longer continuations; with the earlier, longer tests FreeFM ranked
(of 5): taxi 4th over 168 hours, El Nino 3rd over 60 months, Beijing 4th over 31 days, sunspots 2nd over 29 years.
Santa Fe (the official 100-step test) and Lorenz keep their full length.
We also tried three more examples and left them out to keep the original six. FreeFM ranked 3rd on an ECG
(MIT-BIH record 208, 1 s ahead; over 4 s the forecast blew up), 4th on a two-lead ECG (record 100, 1 s ahead) and
1st, narrowly ahead of repeating the last cycle, on the Rossler system (x only, 60 steps ahead).

santafe-laser/   Far-infrared laser in a chaotic regime (Santa Fe competition, series A). 1 column.
                 Train 1000 samples, test = the official 100-sample continuation (contains an intensity collapse).
                 Delays 6 (close to 20).  Source: Weigend & Gershenfeld (1993), "Time Series Prediction:
                 Forecasting the Future and Understanding the Past"; values via the R package TSPred.

sunspots/        Yearly mean sunspot number. 1 column. Train 1700-1979 (280 rows), test 1980-1990 (11 rows).
                 Delays 12.  Source: NOAA NGDC via statsmodels (public domain).

elnino-sst/      Nino 1+2 sea surface temperature (deg C), monthly. 1 column.
                 Train Jan 1950-Dec 2005 (672 rows), test Jan-Dec 2006 (12 rows).
                 Delays 16.  Source: NOAA ERSST.V3B via statsmodels (public domain).

beijing-air/     Beijing daily means, 5 columns: PM2.5 (ug/m3), dew point (C), temperature (C),
                 pressure (hPa), cumulated wind speed (m/s). Train 2010-01-01 to 2014-11-30 (1795 rows),
                 test 2014-12-01 to 2014-12-07 (7 rows). Missing PM2.5 values interpolated.
                 Delays 2.  Source: Liang et al. (2015), UCI "Beijing PM2.5 Data", CC BY 4.0.

nyc-taxi/        NYC taxi passengers per hour. 1 column. Train 2014-07-01 to 2014-10-19 (2664 rows),
                 test the next day, 2014-10-20 (24 rows).
                 Delays 9, spaced 21 rows apart (so they reach back a week).
                 Source: NYC Taxi & Limousine Commission trip records, via the Numenta Anomaly Benchmark.

lorenz/          The Lorenz-63 system (simulated, three columns x, y, z). Train 3,850 rows, test 150 rows.
                 Delays 1 (close to 2). The same example data as the FreeFM blog post.
