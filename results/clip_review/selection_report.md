# Automatic stock clip selection

Sources: official Wikimedia Commons MediaWiki API and Internet Archive metadata APIs.
Candidate ranking uses local OpenCLIP ViT-B/32; YOLO nano + Haar privacy screening.
40 candidates were gathered from the two official APIs. Eligible low-resolution derivatives were downloaded only when metadata reported <=60 MB and <=720p, then trimmed to <=45 seconds for screening. Face detector flags and generic draft zones require human review. License-plate OCR was unavailable, so plate readability is unverified.

Candidates retrieved and screened: 40. Four passed the automated gates; contact-sheet review found three unrelated or unsuitable. One remains as a closest alternative only; zero clips are accepted as a good match for the requested property-monitoring scenarios.

| Candidate | Source | License | CLIP max cosine | Scene changes | Result | Reason |
|---|---|---|---:|---:|---|---|
| File:En.Wikipedia-VideoWiki-Rabindranath Tagore.webm | Wikimedia Commons | Public Domain | 0.000 | 0 | REJECTED | shorter than 8 seconds or unreadable; no decodable 8-frame sample |
| first out of the gate | Internet Archive | Public Domain | 0.000 | 0 | REJECTED | shorter than 8 seconds or unreadable; no decodable 8-frame sample |
| Betts Park, Anerley (videos) | Internet Archive | Public Domain | 0.232 | 0 | ALTERNATIVE ONLY | park lawn and path, not a residential yard/driveway |
| KNTV Channel 11 News Reels September 21, 1966 | Internet Archive | Public Domain | 0.198 | 2 | REJECTED | person box taller than 35% in over 20% of frames |
| KNTV Channel 11 News Reels October 5, 1966 | Internet Archive | Public Domain | 0.204 | 1 | REJECTED | person box taller than 35% in over 20% of frames |
| FDR Presidential Conference in Hawaii - July 1944 | Internet Archive | CC0 | 0.217 | 2 | REJECTED | person box taller than 35% in over 20% of frames |
| TOUR THROUGH THE ROUGE PLANT, ca. 1939 | Internet Archive | CC0 | 0.231 | 2 | REJECTED | face exceeds 2% of sampled frame |
| KNTV Channel 11 News Reel June 19, 1966 | Internet Archive | Public Domain | 0.224 | 1 | REJECTED | person box taller than 35% in over 20% of frames |
| KNTV Channel 11 News Reels July 18, 1966 | Internet Archive | Public Domain | 0.198 | 2 | REJECTED AFTER REVIEW | contact sheet shows supermarket shelves, unrelated to requested scenes |
| KNTV Channel 11 News Reel July 25, 1966 | Internet Archive | Public Domain | 0.209 | 3 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| KNTV Channel 11 News Reels April 24, 1966 | Internet Archive | Public Domain | 0.240 | 1 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| KNTV Channel 11 News Reels April 27, 1966 | Internet Archive | Public Domain | 0.201 | 1 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| KNTV Channel 11 News Reels May 2, 1966 | Internet Archive | Public Domain | 0.202 | 2 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| KNTV Channel 15 News Reels May 17, 1966 | Internet Archive | Public Domain | 0.200 | 2 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| Grand Avenue Eastbound and Westbound; Pacific Beach Drive Eastbound and Westbound | Internet Archive | Public Domain | 0.249 | 1 | REJECTED AFTER REVIEW | road-level dashcam has a persistent lower-third and timecode; no driveway or gate |
| KNTV Channel 11 News Reels May 22, 1966 | Internet Archive | Public Domain | 0.228 | 2 | REJECTED | face exceeds 2% of sampled frame |
| Marshall Dill, Sr., Reel #006 | Internet Archive | Public Domain | 0.216 | 2 | REJECTED | person box taller than 35% in over 20% of frames |
| Interview with Phung Huynh part 5 | Internet Archive | Public Domain | 0.220 | 0 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| ["Lesson #1 Film, 4/6/1968."] | Internet Archive | Public Domain | 0.227 | 2 | REJECTED | person box taller than 35% in over 20% of frames |
| California Fish and Game Spot | Internet Archive | Public Domain | 0.207 | 3 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| File:Bodycam Shows Deputy Smashing Car Window After Woman Refuses To Get Out.webm | Wikimedia Commons | Public Domain | 0.000 | 0 | REJECTED | metadata file size exceeds 60 MB |
| Electric Entourage | Internet Archive | CC BY 3.0 | 0.200 | 3 | REJECTED | face exceeds 2% of sampled frame |
| KNTV Channel 11 News Reels January 20, 1966 | Internet Archive | Public Domain | 0.221 | 2 | REJECTED | large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| Paris, parking ours, parking restriction, party favors | Internet Archive | Public Domain | 0.237 | 0 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Lawyer John Koenig on how people make money with Free Software 01 | Internet Archive | CC BY-SA 3.0 | 0.193 | 0 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Kenneth Wyrick, Community Technology Activist 04 | Internet Archive | CC BY-SA 3.0 | 0.198 | 0 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Lindependence 2008 co-organizer Ken Starks discusses the project 01 | Internet Archive | CC BY-SA 3.0 | 0.182 | 0 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Doc Searls, author, journalist, teacher, performer, blogger, connector, maven 09 | Internet Archive | CC BY-SA 3.0 | 0.202 | 0 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Dolby Linux wizard John Gilbert gives us a look inside the movie industry 08 | Internet Archive | CC BY-SA 3.0 | 0.218 | 0 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| California 500 60 sec spot | Internet Archive | Public Domain | 0.191 | 6 | REJECTED | heavy cuts: 6 scene changes; person box taller than 35% in over 20% of frames |
| [Jon Stewart] " SEPTEMBER 11 VICTIM COMPENSATION FUND REAUTHORIZATION" ( JUNE 11, 2019) | Internet Archive | CC0 | 0.167 | 0 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Gabriella Coleman, an anthropologist, explains Free Software culture 08 | Internet Archive | CC BY-SA 3.0 | 0.213 | 0 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Kevin Foreman, General Manager at RealNetworks 03 | Internet Archive | CC BY-SA 3.0 | 0.204 | 0 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Natasha Humphries on globalization and job security with Free Open Source Software 08 | Internet Archive | CC BY-SA 3.0 | 0.198 | 0 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Dolby Linux wizard John Gilbert gives us a look inside the movie industry 07 | Internet Archive | CC BY-SA 3.0 | 0.218 | 0 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| Digital Tipping Point: Victor Stone talks about music, Free Software, Creative Commons and life at Microsoft 19 | Internet Archive | CC BY-SA 3.0 | 0.190 | 0 | REJECTED | face exceeds 2% of sampled frame; large static text/watermark overlay detected; person box taller than 35% in over 20% of frames |
| BILDER VOM EINSATZ DER LUFTWAFFE IM POLENFELDZUR (Reel 1 of 2) | Internet Archive | CC0 | 0.193 | 1 | REJECTED | large static text/watermark overlay detected; YOLO detected no vehicle/person |
| ADVANCE INTO POLAND (Reel 3 of 4) | Internet Archive | CC0 | 0.220 | 1 | REJECTED AFTER REVIEW | contact sheet shows historical bridge construction, unrelated to requested scenes |
| The Pittsburgh | Internet Archive | CC0 | 0.235 | 1 | REJECTED | face exceeds 2% of sampled frame; person box taller than 35% in over 20% of frames |
| Checkered Finish Line Racing Cars Flag | Internet Archive | CC0 | 0.207 | 0 | REJECTED | person box taller than 35% in over 20% of frames |

## Selection coverage

The available categories were low relevance; no candidate covers person-at-gate at night, animal in a yard at night, or residential arrival/return in the inspected frames.

The single closest alternative has the following five-prompt cosine scores:

| Candidate | Vehicle | Person night | Empty yard | Animal night | Elevated |
|---|---:|---:|---:|---:|---:|
| Betts Park lawn/path | 0.2101 | 0.1935 | 0.2324 | 0.1885 | 0.1952 |

These are cosine similarities, not calibrated probabilities. For the other 38 candidates the initial
run persisted only each candidate's maximum score, not the complete prompt-score vector; those
vectors are not reconstructed or fabricated here.

## Closest alternatives for user review

- Betts Park: empty park lawn and path, no residential yard or gate visible.
- Grand Avenue road traffic: rejected after visual review due to its persistent lower-third and timecode overlay, in addition to lacking a driveway or gate.
- The WWII bridge and supermarket reels were rejected as unrelated.
