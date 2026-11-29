Example data for FreeFM Lab (https://shoelim.github.io/freefm-lab/)
Each folder has train.txt and test.txt: rows = time steps, columns = variables, whitespace separated.
The first line, starting with #, names the columns.
Upload both files; FreeFM forecasts as many steps as test.txt has rows.
"Delays" = the app's default, chosen by a backtest on the end of train.txt (never on test.txt).

santafe-laser/   Far-infrared laser in a chaotic regime (Santa Fe competition, series A). 1 column.
                 Train 1000 samples, test = the official 100-sample continuation (contains an intensity collapse).
                 Delays 6.  Source: Weigend & Gershenfeld (1993), "Time Series Prediction:
                 Forecasting the Future and Understanding the Past"; values via the R package TSPred.

sunspots/        Yearly mean sunspot number. 1 column. Train 1700-1979 (280 rows), test 1980-2008 (29 rows).
                 Delays 5.  Source: NOAA NGDC via statsmodels (public domain).

elnino-sst/      Nino 1+2 sea surface temperature (deg C), monthly. 1 column.
                 Train Jan 1950-Dec 2005 (672 rows), test Jan 2006-Dec 2010 (60 rows).
                 Delays 18.  Source: NOAA ERSST.V3B via statsmodels (public domain).

beijing-air/     Beijing daily means, 5 columns: PM2.5 (ug/m3), dew point (C), temperature (C),
                 pressure (hPa), cumulated wind speed (m/s). Train 2010-01-01 to 2014-11-30 (1795 rows),
                 test Dec 2014 (31 rows). Missing PM2.5 values interpolated.
                 Delays 3.  Source: Liang et al. (2015), UCI "Beijing PM2.5 Data", CC BY 4.0.

nyc-taxi/        NYC taxi passengers per hour. 1 column. Train 2014-07-01 to 2014-10-19 (2664 rows),
                 test the following week, 2014-10-20 to 2014-10-26 (168 rows).
                 Delays 12.
                 Source: NYC Taxi & Limousine Commission trip records, via the Numenta Anomaly Benchmark.

lorenz/          The Lorenz-63 system (simulated, three columns x, y, z). Train 3,850 rows, test 150 rows.
                 Delays 1. The same example data as the FreeFM blog post.
