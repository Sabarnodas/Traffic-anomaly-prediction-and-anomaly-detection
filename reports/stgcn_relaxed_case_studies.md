# Relaxed STGCN Anomaly Case Studies

## Overview

- Event-level anomaly cases: 140
- isolated_high_volume_candidate: 68
- isolated_low_volume_candidate: 26
- localized_low_volume_candidate: 18
- localized_high_volume_candidate: 17
- directional_candidate: 9
- weather_like_candidate: 1
- demand_surge_candidate: 1

These narratives are attribution candidates based on directional pairing and DFAI evidence only. They are not exogenously confirmed by overlapping weather, taxi, or event data yet.

## Directional Candidates

1. **2020-11-20 21:00 | Brooklyn | segment 42955 | directional_candidate**
   Confidence: `moderate`
   Narrative: On 2020-11-20 21:00, ALBANY AVE (MIDWOOD ST to RUTLAND RD) in Brooklyn showed a directional candidate on NB. The lead movement was NB at -342.5 vehicles versus forecast, while the opposite direction remained within the normal band. DFAI was -0.308 with a robust z-score of 3.93 against a directional threshold of 3.54, which supports a one-sided flow imbalance.
2. **2020-11-21 15:00 | Manhattan | segment 32932 | directional_candidate**
   Confidence: `moderate`
   Narrative: On 2020-11-21 15:00, 3 AVENUE (EAST 12 STREET to EAST 13 STREET) in Manhattan showed a directional candidate on NB. The lead movement was NB at +734.6 vehicles versus forecast, while the opposite direction remained within the normal band. DFAI was 0.170 with a robust z-score of 13.44 against a directional threshold of 3.54, which supports a one-sided flow imbalance.
3. **2020-11-14 15:00 | Manhattan | segment 32932 | directional_candidate**
   Confidence: `moderate`
   Narrative: On 2020-11-14 15:00, 3 AVENUE (EAST 12 STREET to EAST 13 STREET) in Manhattan showed a directional candidate on NB. The lead movement was NB at +703.9 vehicles versus forecast, while the opposite direction remained within the normal band. DFAI was 0.126 with a robust z-score of 9.19 against a directional threshold of 3.54, which supports a one-sided flow imbalance.
4. **2020-11-21 16:00 | Queens | segment 101855 | directional_candidate**
   Confidence: `moderate`
   Narrative: On 2020-11-21 16:00, MARATHON PKWY (DEEPDALE AVE to RUSHMORE AVE) in Queens showed a directional candidate on NB. The lead movement was NB at -266.2 vehicles versus forecast, while the opposite direction remained within the normal band. DFAI was -0.192 with a robust z-score of -4.72 against a directional threshold of 3.54, which supports a one-sided flow imbalance.
5. **2020-11-20 08:00 | Brooklyn | segment 47518 | directional_candidate**
   Confidence: `moderate`
   Narrative: On 2020-11-20 08:00, Pennsylvania Avenue (New Lots Avenue to Hegeman Avenue) in Brooklyn showed a directional candidate on NB. The lead movement was NB at +423.9 vehicles versus forecast, while the opposite direction remained within the normal band. DFAI was 0.199 with a robust z-score of 8.48 against a directional threshold of 3.54, which supports a one-sided flow imbalance.

## Weather-Like Candidates

1. **2020-11-21 02:00 | Manhattan | segment 33255 | weather_like_candidate**
   Confidence: `high`
   Narrative: On 2020-11-21 02:00, AVENUE B (EAST 11 STREET to EAST 12 STREET) in Manhattan was tagged as a weather-like candidate because both directions moved down together (NB -290.1 vehicles; SB -344.6 vehicles). DFAI stayed balanced at -0.085 (robust z -1.30), below the imbalance threshold of 3.54, so the drop looked corridor-wide rather than directional.

## Demand-Surge Candidates

1. **2020-11-14 22:00 | Manhattan | segment 32932 | demand_surge_candidate**
   Confidence: `high`
   Narrative: On 2020-11-14 22:00, 3 AVENUE (EAST 12 STREET to EAST 13 STREET) in Manhattan was tagged as a demand-surge candidate because both directions ran above forecast (NB +598.8 vehicles; SB +351.5 vehicles). DFAI was 0.273 with robust z 1.83, below the directional cutoff of 3.54, which makes the surge look symmetric.
