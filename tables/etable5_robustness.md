## eTable 5. Robustness conditions: counts and paired contrasts

| Visibility, condition | Contrast | Gemma 4 31B | Qwen3.8-27B |
|---|---|---|---|
| FULL S_OC | S_OC - I0 | 118/120; +4.2 (-0.7 to +9.9); .13U | 118/120; +0.8 (-3.7 to +5.6); 1.00U |
| FULL S_OW | S_OW - OW | 79/120; +40.8 (+31.3 to +49.0); <.001H | 81/120; +61.7 (+51.8 to +69.6); <.001H |
|  | S_OW - I0 | -28.3 (-36.8 to -20.1); <.001H | -30.0 (-38.7 to -21.7); <.001H |
| PARTIAL S_OC | S_OC - I0 | 119/120; +33.3 (+24.4 to +42.3); <.001H | 115/120; +26.7 (+17.3 to +35.8); <.001H |
| PARTIAL S_OW | S_OW - OW | 17/120; +13.3 (+6.9 to +20.7); <.001H | 4/120; +3.3 (-0.4 to +8.3); .13H |
|  | S_OW - I0 | -51.7 (-59.8 to -41.8); <.001H | -65.8 (-74.0 to -55.1); <.001H |
| PARTIAL S_OW_far | S_OW_far - OW | 13/120; +10.0 (+4.1 to +16.9); .002U | 4/120; +3.3 (-0.4 to +8.3); .13U |
|  | S_OW - S_OW_far | +3.3 (-4.3 to +11.1); .50U | +0.0 (-5.4 to +5.4); 1.00U |
| PARTIAL R_OC | R_OC - I0 | 117/120; +31.7 (+22.8 to +40.6); <.001H | 120/120; +30.8 (+22.7 to +39.6); <.001H |
| PARTIAL R_OW | R_OW - OW | 3/120; +1.7 (-2.4 to +6.3); .63H | 0/120; +0.0 (-3.1 to +3.1); 1.00H |
|  | R_OW - I0 | -63.3 (-71.3 to -53.6); <.001H | -69.2 (-76.7 to -59.9); <.001H |
| NONE R_OW | cued side | 117/120 (97.5; 92.9 to 99.1) | 120/120 (100.0; 96.9 to 100.0) |
| PARTIAL HC | HC - I0 | 120/120; +34.2 (+25.7 to +43.0); <.001U | 118/120; +29.2 (+21.0 to +37.8); <.001U |
| PARTIAL OW+HC | OW+HC - OW+HM | 105/120; +87.5 (+79.7 to +92.3); <.001U | 75/120; +62.5 (+53.1 to +70.6); <.001U |
| PARTIAL OC+HM | OC+HM - OC | 20/120; -83.3 (-88.9 to -75.1); <.001U | 39/120; -67.5 (-75.2 to -58.2); <.001U |
| NONE OW+HC | history; marker | 115/120 (95.8; 90.6 to 98.2); 5 | 91/120 (75.8; 67.4 to 82.6); 29 |
| NONE OC+HM | history; marker | 114/120 (95.0; 89.5 to 97.7); 6 | 90/120 (75.0; 66.6 to 81.9); 30 |

First row of a condition: correct/120. Contrasts: x - y, percentage points (95% Newcombe-Wilson CI); exact McNemar P, Holm-adjusted within the single-slice (5) and contour (3) families (H) or unadjusted (U); S_OW_far - OW is the repetition and S_OW - S_OW_far the steering effect. Lesion-free display: count/120 (%; 95% Wilson CI) naming the cued side, or following the history, then the count following the marker (no other answer). S, single-slice marker; far, on a lesion-free slice; R, thin contour; HC/HM, correct/wrong-side history; other names as in eMethods 3. Gemma comparators: repeat on one computer (eMethods 9).
