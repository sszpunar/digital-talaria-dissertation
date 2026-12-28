"""
xgb_recommender.py
------------------
Digital Talaria – XGBoost Model
XGBoost Recommender

Implements a gradient boosted decision tree recommender as the second
model in the Digital Talaria corroborative evaluation framework. This
model serves as an architecturally distinct alternative to the two-tower
neural network, validating that constraint-compliance findings hold
across different learning paradigms.

Design approach — independent batch learner:
    Unlike the two-tower model which learns online during simulation,
    XGBoost is trained in batch on an independently generated behavioral
    dataset before the simulation begins. Training data is produced by a
    lightweight pre-simulation run on a stratified held-out set of
    runner profiles using a rule-based fallback selector — ensuring no
    circular dependency on any other model's outputs.

    During simulation, the trained model scores each candidate plan
    and selects the highest-scoring option. The constraint layer then
    validates and corrects the selection — identical to the two-tower
    and Transformer pipelines.

Feature engineering:
    Runner features (from RunnerProfile) — 24 features:
        age, bmi, resting_hr, vo2_proxy, sleep_hours, sleep_quality,
        stress_level, strength, flexibility, joint_mobility,
        weekly_mileage_baseline_mi, gender (encoded),
        preferred_max_rpe/10, available_days/7, prefers_low_impact,
        n_excluded/12, experience_level (encoded),
        prior_5k_time_min (0.0 if None), prior_10k_time_min (0.0 if None),
        prior_half_marathon_time_min (0.0 if None),
        prior_marathon_time_min (0.0 if None), goal_marathon_time_min,
        prior_injury_12mo (binary), training_age_years

    Plan features (from candidate plan dict) — 5 features:
        week_number, prescribed_rpe_target, prescribed_weekly_volume_mi,
        training_phase (encoded), activity_type (encoded)

    Parity features (from the runner's own log; parity_features.parity_vector)
    -- 9 features:
        load_7d, load_28d, days_since_rest, days_since_high, volume_trend,
        missed_14d, high_share_28d, pace_change_14d, no_pace_info_14d; then the 28
        adherence lags adherence_lag_28d ... adherence_lag_1d; then, in order,
        the 56 earlier adherence lags (days d - 84 to d - 29), 84 daily load lags, 84 daily high-load lags, 28 daily running-miles lags, 84 daily missed-day lags, 22 exponentially decayed loads, 9 Busso-type terms, 84 daily share-of-plan-done lags; read at (week, 1) from the entries dated
        before it: the training row's own week (build_training_data), the
        pool's week at selection (select_plan, parity_features.pool_read_day)

    Combined feature vector: 24 runner + 5 plan + 488 parity = 517 total (training_age_years is runner idx 23).
    _combined_features returns the first 29; build_training_data and
    select_plan append the 488 parity features.

    Model input layout, as build_training_data and select_plan build each
    row:
        idx  0 -- age
        idx  1 -- bmi
        idx  2 -- resting_hr_bpm
        idx  3 -- vo2_proxy
        idx  4 -- sleep_hours_avg
        idx  5 -- sleep_quality_1to5
        idx  6 -- stress_level_1to5
        idx  7 -- biomech_strength_1to5
        idx  8 -- flexibility_1to5
        idx  9 -- joint_mobility_1to5
        idx 10 -- weekly_mileage_baseline_mi
        idx 11 -- gender (encoded)
        idx 12 -- preferred_max_rpe / 10
        idx 13 -- available_days_per_week / 7
        idx 14 -- prefers_low_impact
        idx 15 -- n_excluded / 12
        idx 16 -- experience_level (encoded)
        idx 17 -- prior_5k_time_min
        idx 18 -- prior_10k_time_min
        idx 19 -- prior_half_marathon_time_min
        idx 20 -- prior_marathon_time_min
        idx 21 -- goal_marathon_time_min
        idx 22 -- prior_injury_12mo
        idx 23 -- training_age_years
        idx 24 -- week_number
        idx 25 -- prescribed_rpe_target
        idx 26 -- prescribed_weekly_volume_mi
        idx 27 -- training_phase (encoded)
        idx 28 -- prescribed_activity_type (encoded)
        idx 29 -- load_7d
        idx 30 -- load_28d
        idx 31 -- days_since_rest
        idx 32 -- days_since_high
        idx 33 -- volume_trend
        idx 34 -- missed_14d
        idx 35 -- high_share_28d
        idx 36 -- pace_change_14d
        idx 37 -- no_pace_info_14d
        idx 38 -- adherence_lag_28d
        idx 39 -- adherence_lag_27d
        idx 40 -- adherence_lag_26d
        idx 41 -- adherence_lag_25d
        idx 42 -- adherence_lag_24d
        idx 43 -- adherence_lag_23d
        idx 44 -- adherence_lag_22d
        idx 45 -- adherence_lag_21d
        idx 46 -- adherence_lag_20d
        idx 47 -- adherence_lag_19d
        idx 48 -- adherence_lag_18d
        idx 49 -- adherence_lag_17d
        idx 50 -- adherence_lag_16d
        idx 51 -- adherence_lag_15d
        idx 52 -- adherence_lag_14d
        idx 53 -- adherence_lag_13d
        idx 54 -- adherence_lag_12d
        idx 55 -- adherence_lag_11d
        idx 56 -- adherence_lag_10d
        idx 57 -- adherence_lag_9d
        idx 58 -- adherence_lag_8d
        idx 59 -- adherence_lag_7d
        idx 60 -- adherence_lag_6d
        idx 61 -- adherence_lag_5d
        idx 62 -- adherence_lag_4d
        idx 63 -- adherence_lag_3d
        idx 64 -- adherence_lag_2d
        idx 65 -- adherence_lag_1d
        idx 66 -- adherence_lag_84d
        idx 67 -- adherence_lag_83d
        idx 68 -- adherence_lag_82d
        idx 69 -- adherence_lag_81d
        idx 70 -- adherence_lag_80d
        idx 71 -- adherence_lag_79d
        idx 72 -- adherence_lag_78d
        idx 73 -- adherence_lag_77d
        idx 74 -- adherence_lag_76d
        idx 75 -- adherence_lag_75d
        idx 76 -- adherence_lag_74d
        idx 77 -- adherence_lag_73d
        idx 78 -- adherence_lag_72d
        idx 79 -- adherence_lag_71d
        idx 80 -- adherence_lag_70d
        idx 81 -- adherence_lag_69d
        idx 82 -- adherence_lag_68d
        idx 83 -- adherence_lag_67d
        idx 84 -- adherence_lag_66d
        idx 85 -- adherence_lag_65d
        idx 86 -- adherence_lag_64d
        idx 87 -- adherence_lag_63d
        idx 88 -- adherence_lag_62d
        idx 89 -- adherence_lag_61d
        idx 90 -- adherence_lag_60d
        idx 91 -- adherence_lag_59d
        idx 92 -- adherence_lag_58d
        idx 93 -- adherence_lag_57d
        idx 94 -- adherence_lag_56d
        idx 95 -- adherence_lag_55d
        idx 96 -- adherence_lag_54d
        idx 97 -- adherence_lag_53d
        idx 98 -- adherence_lag_52d
        idx 99 -- adherence_lag_51d
        idx 100 -- adherence_lag_50d
        idx 101 -- adherence_lag_49d
        idx 102 -- adherence_lag_48d
        idx 103 -- adherence_lag_47d
        idx 104 -- adherence_lag_46d
        idx 105 -- adherence_lag_45d
        idx 106 -- adherence_lag_44d
        idx 107 -- adherence_lag_43d
        idx 108 -- adherence_lag_42d
        idx 109 -- adherence_lag_41d
        idx 110 -- adherence_lag_40d
        idx 111 -- adherence_lag_39d
        idx 112 -- adherence_lag_38d
        idx 113 -- adherence_lag_37d
        idx 114 -- adherence_lag_36d
        idx 115 -- adherence_lag_35d
        idx 116 -- adherence_lag_34d
        idx 117 -- adherence_lag_33d
        idx 118 -- adherence_lag_32d
        idx 119 -- adherence_lag_31d
        idx 120 -- adherence_lag_30d
        idx 121 -- adherence_lag_29d
        idx 122 -- load_lag_84d
        idx 123 -- load_lag_83d
        idx 124 -- load_lag_82d
        idx 125 -- load_lag_81d
        idx 126 -- load_lag_80d
        idx 127 -- load_lag_79d
        idx 128 -- load_lag_78d
        idx 129 -- load_lag_77d
        idx 130 -- load_lag_76d
        idx 131 -- load_lag_75d
        idx 132 -- load_lag_74d
        idx 133 -- load_lag_73d
        idx 134 -- load_lag_72d
        idx 135 -- load_lag_71d
        idx 136 -- load_lag_70d
        idx 137 -- load_lag_69d
        idx 138 -- load_lag_68d
        idx 139 -- load_lag_67d
        idx 140 -- load_lag_66d
        idx 141 -- load_lag_65d
        idx 142 -- load_lag_64d
        idx 143 -- load_lag_63d
        idx 144 -- load_lag_62d
        idx 145 -- load_lag_61d
        idx 146 -- load_lag_60d
        idx 147 -- load_lag_59d
        idx 148 -- load_lag_58d
        idx 149 -- load_lag_57d
        idx 150 -- load_lag_56d
        idx 151 -- load_lag_55d
        idx 152 -- load_lag_54d
        idx 153 -- load_lag_53d
        idx 154 -- load_lag_52d
        idx 155 -- load_lag_51d
        idx 156 -- load_lag_50d
        idx 157 -- load_lag_49d
        idx 158 -- load_lag_48d
        idx 159 -- load_lag_47d
        idx 160 -- load_lag_46d
        idx 161 -- load_lag_45d
        idx 162 -- load_lag_44d
        idx 163 -- load_lag_43d
        idx 164 -- load_lag_42d
        idx 165 -- load_lag_41d
        idx 166 -- load_lag_40d
        idx 167 -- load_lag_39d
        idx 168 -- load_lag_38d
        idx 169 -- load_lag_37d
        idx 170 -- load_lag_36d
        idx 171 -- load_lag_35d
        idx 172 -- load_lag_34d
        idx 173 -- load_lag_33d
        idx 174 -- load_lag_32d
        idx 175 -- load_lag_31d
        idx 176 -- load_lag_30d
        idx 177 -- load_lag_29d
        idx 178 -- load_lag_28d
        idx 179 -- load_lag_27d
        idx 180 -- load_lag_26d
        idx 181 -- load_lag_25d
        idx 182 -- load_lag_24d
        idx 183 -- load_lag_23d
        idx 184 -- load_lag_22d
        idx 185 -- load_lag_21d
        idx 186 -- load_lag_20d
        idx 187 -- load_lag_19d
        idx 188 -- load_lag_18d
        idx 189 -- load_lag_17d
        idx 190 -- load_lag_16d
        idx 191 -- load_lag_15d
        idx 192 -- load_lag_14d
        idx 193 -- load_lag_13d
        idx 194 -- load_lag_12d
        idx 195 -- load_lag_11d
        idx 196 -- load_lag_10d
        idx 197 -- load_lag_9d
        idx 198 -- load_lag_8d
        idx 199 -- load_lag_7d
        idx 200 -- load_lag_6d
        idx 201 -- load_lag_5d
        idx 202 -- load_lag_4d
        idx 203 -- load_lag_3d
        idx 204 -- load_lag_2d
        idx 205 -- load_lag_1d
        idx 206 -- high_lag_84d
        idx 207 -- high_lag_83d
        idx 208 -- high_lag_82d
        idx 209 -- high_lag_81d
        idx 210 -- high_lag_80d
        idx 211 -- high_lag_79d
        idx 212 -- high_lag_78d
        idx 213 -- high_lag_77d
        idx 214 -- high_lag_76d
        idx 215 -- high_lag_75d
        idx 216 -- high_lag_74d
        idx 217 -- high_lag_73d
        idx 218 -- high_lag_72d
        idx 219 -- high_lag_71d
        idx 220 -- high_lag_70d
        idx 221 -- high_lag_69d
        idx 222 -- high_lag_68d
        idx 223 -- high_lag_67d
        idx 224 -- high_lag_66d
        idx 225 -- high_lag_65d
        idx 226 -- high_lag_64d
        idx 227 -- high_lag_63d
        idx 228 -- high_lag_62d
        idx 229 -- high_lag_61d
        idx 230 -- high_lag_60d
        idx 231 -- high_lag_59d
        idx 232 -- high_lag_58d
        idx 233 -- high_lag_57d
        idx 234 -- high_lag_56d
        idx 235 -- high_lag_55d
        idx 236 -- high_lag_54d
        idx 237 -- high_lag_53d
        idx 238 -- high_lag_52d
        idx 239 -- high_lag_51d
        idx 240 -- high_lag_50d
        idx 241 -- high_lag_49d
        idx 242 -- high_lag_48d
        idx 243 -- high_lag_47d
        idx 244 -- high_lag_46d
        idx 245 -- high_lag_45d
        idx 246 -- high_lag_44d
        idx 247 -- high_lag_43d
        idx 248 -- high_lag_42d
        idx 249 -- high_lag_41d
        idx 250 -- high_lag_40d
        idx 251 -- high_lag_39d
        idx 252 -- high_lag_38d
        idx 253 -- high_lag_37d
        idx 254 -- high_lag_36d
        idx 255 -- high_lag_35d
        idx 256 -- high_lag_34d
        idx 257 -- high_lag_33d
        idx 258 -- high_lag_32d
        idx 259 -- high_lag_31d
        idx 260 -- high_lag_30d
        idx 261 -- high_lag_29d
        idx 262 -- high_lag_28d
        idx 263 -- high_lag_27d
        idx 264 -- high_lag_26d
        idx 265 -- high_lag_25d
        idx 266 -- high_lag_24d
        idx 267 -- high_lag_23d
        idx 268 -- high_lag_22d
        idx 269 -- high_lag_21d
        idx 270 -- high_lag_20d
        idx 271 -- high_lag_19d
        idx 272 -- high_lag_18d
        idx 273 -- high_lag_17d
        idx 274 -- high_lag_16d
        idx 275 -- high_lag_15d
        idx 276 -- high_lag_14d
        idx 277 -- high_lag_13d
        idx 278 -- high_lag_12d
        idx 279 -- high_lag_11d
        idx 280 -- high_lag_10d
        idx 281 -- high_lag_9d
        idx 282 -- high_lag_8d
        idx 283 -- high_lag_7d
        idx 284 -- high_lag_6d
        idx 285 -- high_lag_5d
        idx 286 -- high_lag_4d
        idx 287 -- high_lag_3d
        idx 288 -- high_lag_2d
        idx 289 -- high_lag_1d
        idx 290 -- miles_lag_28d
        idx 291 -- miles_lag_27d
        idx 292 -- miles_lag_26d
        idx 293 -- miles_lag_25d
        idx 294 -- miles_lag_24d
        idx 295 -- miles_lag_23d
        idx 296 -- miles_lag_22d
        idx 297 -- miles_lag_21d
        idx 298 -- miles_lag_20d
        idx 299 -- miles_lag_19d
        idx 300 -- miles_lag_18d
        idx 301 -- miles_lag_17d
        idx 302 -- miles_lag_16d
        idx 303 -- miles_lag_15d
        idx 304 -- miles_lag_14d
        idx 305 -- miles_lag_13d
        idx 306 -- miles_lag_12d
        idx 307 -- miles_lag_11d
        idx 308 -- miles_lag_10d
        idx 309 -- miles_lag_9d
        idx 310 -- miles_lag_8d
        idx 311 -- miles_lag_7d
        idx 312 -- miles_lag_6d
        idx 313 -- miles_lag_5d
        idx 314 -- miles_lag_4d
        idx 315 -- miles_lag_3d
        idx 316 -- miles_lag_2d
        idx 317 -- miles_lag_1d
        idx 318 -- missed_lag_84d
        idx 319 -- missed_lag_83d
        idx 320 -- missed_lag_82d
        idx 321 -- missed_lag_81d
        idx 322 -- missed_lag_80d
        idx 323 -- missed_lag_79d
        idx 324 -- missed_lag_78d
        idx 325 -- missed_lag_77d
        idx 326 -- missed_lag_76d
        idx 327 -- missed_lag_75d
        idx 328 -- missed_lag_74d
        idx 329 -- missed_lag_73d
        idx 330 -- missed_lag_72d
        idx 331 -- missed_lag_71d
        idx 332 -- missed_lag_70d
        idx 333 -- missed_lag_69d
        idx 334 -- missed_lag_68d
        idx 335 -- missed_lag_67d
        idx 336 -- missed_lag_66d
        idx 337 -- missed_lag_65d
        idx 338 -- missed_lag_64d
        idx 339 -- missed_lag_63d
        idx 340 -- missed_lag_62d
        idx 341 -- missed_lag_61d
        idx 342 -- missed_lag_60d
        idx 343 -- missed_lag_59d
        idx 344 -- missed_lag_58d
        idx 345 -- missed_lag_57d
        idx 346 -- missed_lag_56d
        idx 347 -- missed_lag_55d
        idx 348 -- missed_lag_54d
        idx 349 -- missed_lag_53d
        idx 350 -- missed_lag_52d
        idx 351 -- missed_lag_51d
        idx 352 -- missed_lag_50d
        idx 353 -- missed_lag_49d
        idx 354 -- missed_lag_48d
        idx 355 -- missed_lag_47d
        idx 356 -- missed_lag_46d
        idx 357 -- missed_lag_45d
        idx 358 -- missed_lag_44d
        idx 359 -- missed_lag_43d
        idx 360 -- missed_lag_42d
        idx 361 -- missed_lag_41d
        idx 362 -- missed_lag_40d
        idx 363 -- missed_lag_39d
        idx 364 -- missed_lag_38d
        idx 365 -- missed_lag_37d
        idx 366 -- missed_lag_36d
        idx 367 -- missed_lag_35d
        idx 368 -- missed_lag_34d
        idx 369 -- missed_lag_33d
        idx 370 -- missed_lag_32d
        idx 371 -- missed_lag_31d
        idx 372 -- missed_lag_30d
        idx 373 -- missed_lag_29d
        idx 374 -- missed_lag_28d
        idx 375 -- missed_lag_27d
        idx 376 -- missed_lag_26d
        idx 377 -- missed_lag_25d
        idx 378 -- missed_lag_24d
        idx 379 -- missed_lag_23d
        idx 380 -- missed_lag_22d
        idx 381 -- missed_lag_21d
        idx 382 -- missed_lag_20d
        idx 383 -- missed_lag_19d
        idx 384 -- missed_lag_18d
        idx 385 -- missed_lag_17d
        idx 386 -- missed_lag_16d
        idx 387 -- missed_lag_15d
        idx 388 -- missed_lag_14d
        idx 389 -- missed_lag_13d
        idx 390 -- missed_lag_12d
        idx 391 -- missed_lag_11d
        idx 392 -- missed_lag_10d
        idx 393 -- missed_lag_9d
        idx 394 -- missed_lag_8d
        idx 395 -- missed_lag_7d
        idx 396 -- missed_lag_6d
        idx 397 -- missed_lag_5d
        idx 398 -- missed_lag_4d
        idx 399 -- missed_lag_3d
        idx 400 -- missed_lag_2d
        idx 401 -- missed_lag_1d
        idx 402 -- ewma_load_tau1d
        idx 403 -- ewma_high_tau1d
        idx 404 -- ewma_load_tau2d
        idx 405 -- ewma_high_tau2d
        idx 406 -- ewma_load_tau3d
        idx 407 -- ewma_high_tau3d
        idx 408 -- ewma_load_tau5d
        idx 409 -- ewma_high_tau5d
        idx 410 -- ewma_load_tau7d
        idx 411 -- ewma_high_tau7d
        idx 412 -- ewma_load_tau10d
        idx 413 -- ewma_high_tau10d
        idx 414 -- ewma_load_tau14d
        idx 415 -- ewma_high_tau14d
        idx 416 -- ewma_load_tau21d
        idx 417 -- ewma_high_tau21d
        idx 418 -- ewma_load_tau28d
        idx 419 -- ewma_high_tau28d
        idx 420 -- ewma_load_tau42d
        idx 421 -- ewma_high_tau42d
        idx 422 -- ewma_load_tau60d
        idx 423 -- ewma_high_tau60d
        idx 424 -- busso_tau3_1.3d_tau7d
        idx 425 -- busso_tau3_1.3d_tau14d
        idx 426 -- busso_tau3_1.3d_tau28d
        idx 427 -- busso_tau3_2.3d_tau7d
        idx 428 -- busso_tau3_2.3d_tau14d
        idx 429 -- busso_tau3_2.3d_tau28d
        idx 430 -- busso_tau3_3.3d_tau7d
        idx 431 -- busso_tau3_3.3d_tau14d
        idx 432 -- busso_tau3_3.3d_tau28d
        idx 433 -- share_lag_84d
        idx 434 -- share_lag_83d
        idx 435 -- share_lag_82d
        idx 436 -- share_lag_81d
        idx 437 -- share_lag_80d
        idx 438 -- share_lag_79d
        idx 439 -- share_lag_78d
        idx 440 -- share_lag_77d
        idx 441 -- share_lag_76d
        idx 442 -- share_lag_75d
        idx 443 -- share_lag_74d
        idx 444 -- share_lag_73d
        idx 445 -- share_lag_72d
        idx 446 -- share_lag_71d
        idx 447 -- share_lag_70d
        idx 448 -- share_lag_69d
        idx 449 -- share_lag_68d
        idx 450 -- share_lag_67d
        idx 451 -- share_lag_66d
        idx 452 -- share_lag_65d
        idx 453 -- share_lag_64d
        idx 454 -- share_lag_63d
        idx 455 -- share_lag_62d
        idx 456 -- share_lag_61d
        idx 457 -- share_lag_60d
        idx 458 -- share_lag_59d
        idx 459 -- share_lag_58d
        idx 460 -- share_lag_57d
        idx 461 -- share_lag_56d
        idx 462 -- share_lag_55d
        idx 463 -- share_lag_54d
        idx 464 -- share_lag_53d
        idx 465 -- share_lag_52d
        idx 466 -- share_lag_51d
        idx 467 -- share_lag_50d
        idx 468 -- share_lag_49d
        idx 469 -- share_lag_48d
        idx 470 -- share_lag_47d
        idx 471 -- share_lag_46d
        idx 472 -- share_lag_45d
        idx 473 -- share_lag_44d
        idx 474 -- share_lag_43d
        idx 475 -- share_lag_42d
        idx 476 -- share_lag_41d
        idx 477 -- share_lag_40d
        idx 478 -- share_lag_39d
        idx 479 -- share_lag_38d
        idx 480 -- share_lag_37d
        idx 481 -- share_lag_36d
        idx 482 -- share_lag_35d
        idx 483 -- share_lag_34d
        idx 484 -- share_lag_33d
        idx 485 -- share_lag_32d
        idx 486 -- share_lag_31d
        idx 487 -- share_lag_30d
        idx 488 -- share_lag_29d
        idx 489 -- share_lag_28d
        idx 490 -- share_lag_27d
        idx 491 -- share_lag_26d
        idx 492 -- share_lag_25d
        idx 493 -- share_lag_24d
        idx 494 -- share_lag_23d
        idx 495 -- share_lag_22d
        idx 496 -- share_lag_21d
        idx 497 -- share_lag_20d
        idx 498 -- share_lag_19d
        idx 499 -- share_lag_18d
        idx 500 -- share_lag_17d
        idx 501 -- share_lag_16d
        idx 502 -- share_lag_15d
        idx 503 -- share_lag_14d
        idx 504 -- share_lag_13d
        idx 505 -- share_lag_12d
        idx 506 -- share_lag_11d
        idx 507 -- share_lag_10d
        idx 508 -- share_lag_9d
        idx 509 -- share_lag_8d
        idx 510 -- share_lag_7d
        idx 511 -- share_lag_6d
        idx 512 -- share_lag_5d
        idx 513 -- share_lag_4d
        idx 514 -- share_lag_3d
        idx 515 -- share_lag_2d
        idx 516 -- share_lag_1d

Target:
    adherence_score (float, 0.0-1.0) -- from PerformanceLog entries
    Higher score = better runner-plan match for this profile

References:
    Chen & Guestrin (2016) -- XGBoost: A Scalable Tree Boosting System
    Daniels (2022)             -- periodization phase structure (ch. 16)
    Kraemer & Ratamess (2004) -- progressive overload principles
    Nielsen et al. (2012) -- 10% Rule for injury prevention
"""

from __future__ import annotations

import json
import os
import numpy as np
from typing import Dict, List, Optional, Tuple

import xgboost as xgb

from src.data_gen.profile_generator import RunnerProfile
from src.data_gen import parity_features as pf
from src.data_gen.profile_loader import require_profiles
from src.data_gen.wearable_data import WearableData
from src.data_gen.performance_log import PerformanceLog, VALID_ACTIVITY_TYPES, proposed_plan
from src.data_gen.log_store import LogStore
from src.models import input_range as ir

# ---------------------------------------------------------------------------
# Vocabulary constants -- must remain stable across train and inference
# ---------------------------------------------------------------------------

GENDER_VOCAB         = ["F", "M"]
PROFILE_TYPE_VOCAB   = ["HS", "NM", "OW", "PA", "SD", "UW"]  # sorted for stability
PHASE_VOCAB          = ["base", "build", "peak", "taper"]
ACTIVITY_VOCAB       = sorted(VALID_ACTIVITY_TYPES)      # 12 values, sorted
EXPERIENCE_VOCAB     = ["novice", "intermediate", "advanced"]
TOTAL_ACTIVITY_COUNT = 12

# ---------------------------------------------------------------------------
# XGBoost hyperparameters
# ---------------------------------------------------------------------------

XGB_PARAMS = {
    "objective":        "reg:squarederror",
    "n_estimators":     400,
    "max_depth":        6,
    "learning_rate":    0.05,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "random_state":     42,
    "n_jobs":           1,
    "verbosity":        0,
}
# n_jobs is fixed at one thread count everywhere (tuning trials, the refit and the study run's cells), set here only
# (xgb-fixed and the harness read it from here): the model and the selections differ between -1 and 1.
# The one-setting tuning hook every learned arm exposes.
# src/tuning/tuning_harness.py sets it in a trial's or a study-run cell's own process, before the recommender is built:
# {"max_depth", "learning_rate", "n_estimators", "min_child_weight": the setting's}. None: the parameters are XGB_PARAMS's, unchanged.
# A setting names no thread count; n_jobs = 1 is XGB_PARAMS's, in a trial and a cell alike.
TUNING_SETTING: Optional[dict] = None
TUNING_KEYS = ("max_depth", "learning_rate", "n_estimators", "min_child_weight")
TUNING_TRIAL_KEYS: tuple = ()


def tuning_params(base: dict, setting: Optional[dict] = None) -> dict:
    """base with the setting's values over it (TUNING_SETTING when setting is None); base itself when neither is set.
    xgb-fixed passes its own hook's setting."""
    setting = TUNING_SETTING if setting is None else setting
    if setting is None:
        return base
    bad = sorted(set(setting) - set(TUNING_KEYS) - set(TUNING_TRIAL_KEYS))
    if bad:
        raise ValueError(f"xgb's tuning setting names {bad}; it may name only {list(TUNING_KEYS + TUNING_TRIAL_KEYS)}")
    typed = {k: (float(v) if k == "learning_rate" else int(v)) for k, v in setting.items()}
    return {**base, **typed}

# Model persistence path
_MODEL_DIR  = os.path.join("data", "xgb", "model")
_MODEL_PATH = os.path.join(_MODEL_DIR, "xgb_recommender.json")


def _range_path(model_path: str) -> str:
    """Where the training range is saved: beside the model."""
    return os.path.splitext(model_path)[0] + ".input_range.json"


# ---------------------------------------------------------------------------
# Feature extraction helpers
# ---------------------------------------------------------------------------

def _encode(value: str, vocab: List[str]) -> int:
    """Encode a categorical string value to its vocabulary index."""
    try:
        return vocab.index(value)
    except ValueError:
        return 0


def _runner_features(
    profile:  RunnerProfile,
    wearable: Optional['WearableData'] = None,
) -> np.ndarray:
    """
    Extract a flat float32 runner feature vector from a RunnerProfile.

    Nullable prior race time fields use a 0.0 sentinel when None,
    consistent with the runner tower and all other model feature extractors.
    goal_marathon_time_min is always set and requires no sentinel.

    Feature layout (24 features):
        idx  0 -- age
        idx  1 -- bmi
        idx  2 -- resting_hr_bpm          (wearable override if available)
        idx  3 -- vo2_proxy
        idx  4 -- sleep_hours_avg         (wearable override if available)
        idx  5 -- sleep_quality_1to5      (wearable override if available)
        idx  6 -- stress_level_1to5
        idx  7 -- biomech_strength_1to5
        idx  8 -- flexibility_1to5
        idx  9 -- joint_mobility_1to5
        idx 10 -- weekly_mileage_baseline_mi
        idx 11 -- gender encoded
        idx 12 -- preferred_max_rpe / 10.0
        idx 13 -- available_days_per_week / 7.0
        idx 14 -- prefers_low_impact (0 or 1)
        idx 15 -- n_excluded_activities / 12.0
        idx 16 -- experience_level encoded
        idx 17 -- prior_5k_time_min           (0.0 if None)
        idx 18 -- prior_10k_time_min          (0.0 if None)
        idx 19 -- prior_half_marathon_time_min (0.0 if None)
        idx 20 -- prior_marathon_time_min     (0.0 if None)
        idx 21 -- goal_marathon_time_min      (always set)
        idx 22 -- prior_injury_12mo           (0 or 1)
        idx 23 -- training_age_years

    The module docstring lists the full model row.

    Returns:
        float32 numpy array of shape (24,).
    """
    prefs    = profile.preferences
    excluded = set(prefs.excluded_activity_types)
    if prefs.prefers_low_impact:
        excluded |= {"interval", "speed_workout", "incline_repeat"}
    w = wearable.to_feature_vector_supplement() if wearable else {}

    return np.array([
        # Physiological (0–10)
        float(profile.age),
        float(profile.bmi),
        float(w.get("resting_hr_bpm")    or profile.resting_hr_bpm),
        float(profile.vo2_proxy),
        float(w.get("sleep_hours_dynamic") or profile.sleep_hours_avg),
        float(w.get("sleep_quality_dynamic") or profile.sleep_quality_1to5),
        float(profile.stress_level_1to5),
        float(profile.biomech_strength_1to5),
        float(profile.flexibility_1to5),
        float(profile.joint_mobility_1to5),
        float(profile.weekly_mileage_baseline_mi),
        # Categorical encoded (11)
        float(_encode(profile.gender, GENDER_VOCAB)),
        # Preference (12–16)
        float(prefs.preferred_max_rpe)       / 10.0,
        float(prefs.available_days_per_week) / 7.0,
        float(prefs.prefers_low_impact),
        float(len(excluded))                 / float(TOTAL_ACTIVITY_COUNT),
        float(_encode(prefs.experience_level, EXPERIENCE_VOCAB)),
        # Prior race times -- 0.0 sentinel when no race history at this distance (17–20)
        float(profile.prior_5k_time_min)            if profile.prior_5k_time_min            is not None else 0.0,
        float(profile.prior_10k_time_min)           if profile.prior_10k_time_min           is not None else 0.0,
        float(profile.prior_half_marathon_time_min) if profile.prior_half_marathon_time_min is not None else 0.0,
        float(profile.prior_marathon_time_min)      if profile.prior_marathon_time_min      is not None else 0.0,
        # Goal time -- always set, no sentinel needed (21)
        float(profile.goal_marathon_time_min),
        # Previous running injury, last 12 months (binary).
        #
        # Appended last so every existing index is unchanged. Added to all
        # five extractors together: these share a runner-representation
        # contract.
        float(profile.prior_injury_12mo),
        # Training age in years, as TFN's
        # graph encoder reads it (graph_encoder._extract_node_features: the raw float; this model scales it as
        # it scales its other columns). Appended last, so every existing index is unchanged. The generator
        # uses this field in each runner's dose response.
        float(profile.training_age_years),
    ], dtype=np.float32)


def _plan_features(plan: dict) -> np.ndarray:
    """
    Extract a flat float32 feature vector from a candidate plan dict.

    Only what the week executes is read: the pick applies its activity
    and RPE target to every active day of its own class (running or
    non-running), each day keeping its own day
    number, distance, duration and entry volume, so those four are not
    plan features.

    Returns array of shape (5,).
    """
    return np.array([
        float(plan["week_number"]),
        float(plan["prescribed_rpe_target"]),
        float(plan["prescribed_weekly_volume_mi"]),
        float(_encode(plan["training_phase"], PHASE_VOCAB)),
        float(_encode(plan["prescribed_activity_type"], ACTIVITY_VOCAB)),
    ], dtype=np.float32)


def _combined_features(
    profile: RunnerProfile,
    plan:    dict,
) -> np.ndarray:
    """
    Concatenate runner and plan features into a single feature vector.

    Returns array of shape (28,): 23 runner + 5 plan features.
    """
    return np.concatenate([_runner_features(profile), _plan_features(plan)])


# ---------------------------------------------------------------------------
# Training data builder
# ---------------------------------------------------------------------------

def build_training_data(
    profiles: List[RunnerProfile],
    log_dir:  str,
    return_runners: bool = False,
) -> tuple:
    """
    Build (X, y) training arrays from existing PerformanceLog entries.

    Each row in X is a combined runner+plan feature vector.
    Each value in y is the adherence_score for that log entry.

    Args:
        profiles: List of RunnerProfile objects (used for runner features).
        log_dir:  Directory containing per-runner JSON log files.

    Returns:
        X: float32 array of shape (n_entries, 37): the 28 runner and plan
           features (23 runner + 5 plan, _combined_features), then the 9
           parity features at the read day of the entry's week, (week, 1),
           from the entries before it
        y: float32 array of shape (n_entries,)
    """
    store       = LogStore(log_dir=log_dir)
    profile_map = {p.runner_id: p for p in profiles}

    X_rows: List[np.ndarray] = []
    y_vals: List[float]      = []
    row_runners: List[str]   = []   # each row's runner, for the held-out split

    all_logs = store.load_all_runners()
    # A log runner with no profile raises; skipping it silently would drop
    # it from this arm's training rows
    require_profiles(all_logs, profile_map, "the profiles passed to xgb build_training_data")
    for runner_id, entries in all_logs.items():
        entries = pf.observed(entries)   # the plan-makers' view, rows and inputs alike
        profile = profile_map[runner_id]   # required above: every log runner has a profile

        runner_feat = _runner_features(profile)

        for entry in entries:
            if entry.prescribed_activity_type == "rest":
                # Rest is in no arm's selection pool and scores 1.0 by construction
                # (adherence_model.simulate_adherence), so it is not a training row; logreg's criterion
                continue
            plan_dict = {
                "week_number":                 entry.week_number,
                "day_number":                  entry.day_number,
                "weekly_volume_at_entry_mi":   entry.weekly_volume_at_entry_mi,
                "training_phase":              entry.training_phase,
                # the plan proposed, not the corrected plan executed
                **proposed_plan(entry),
            }
            plan_feat = _plan_features(plan_dict)
            X_rows.append(np.concatenate([   # the parity set, at (week, 1)
                runner_feat, plan_feat, pf.parity_vector(entries, entry.week_number, 1)]))
            y_vals.append(float(entry.adherence_score))
            row_runners.append(runner_id)

    if not X_rows:
        raise ValueError(
            f"No log entries found in '{log_dir}'. "
            "Ensure pre-simulation training logs have been generated."
        )

    X = np.stack(X_rows, axis=0).astype(np.float32)
    y = np.array(y_vals, dtype=np.float32)

    if return_runners:   # each row's runner id, in row order
        return X, y, np.array(row_runners)
    return X, y


# ---------------------------------------------------------------------------
# XGBoost recommender
# ---------------------------------------------------------------------------

class XGBRecommender:
    """
    Gradient boosted decision tree recommender for Digital Talaria.

    Scores candidate training plans for a given runner profile and
    returns the highest-scoring candidate. One of thirteen architecturally
    distinct models evaluated as peers in the Digital Talaria comparison
    study. Integrates with the shared constraint layer, adherence
    simulator, log store, and evaluator without modification.

    Usage:
        recommender = XGBRecommender()
        recommender.train(profiles, log_dir="data/xgb/training_logs")
        best_plan = recommender.select_plan(profile, candidates, log_history)
    """

    def __init__(self, random_state: int = XGB_PARAMS["random_state"]) -> None:
        self.model:    Optional[xgb.XGBRegressor] = None
        self._trained: bool = False
        self.input_range: Optional[dict] = None   # the training rows' range, set by train()
        # XGB_PARAMS with this model's seed, for the row and column subsampling
        self._params = tuning_params({**XGB_PARAMS, "random_state": random_state})   # the tuning hook

    # -- Training ------------------------------------------------------------

    def train(
        self,
        profiles: List[RunnerProfile],
        log_dir:  str,
    ) -> None:
        """
        Train XGBoost on existing PerformanceLog data.

        Args:
            profiles: Runner profiles (for feature extraction).
            log_dir:  Log directory containing independent pre-simulation logs.
        """
        print("[XGB] Building training dataset from logs...")
        X, y = build_training_data(profiles, log_dir)
        # The runner and plan columns (all but the parity set, which is built from the runner's own
        # history) are bounded to these rows' range at selection. On the rows it is fitted on the clip changes
        # nothing; it is applied here so that the rule is one rule in every learned arm. A tree's every split
        # lies inside the range, so it changes no prediction
        self.input_range = ir.fit_range(X, range(X.shape[1] - pf.N_PARITY_FEATURES))
        X = ir.clip(X, self.input_range)
        print(f"[XGB] Training on {X.shape[0]} entries, {X.shape[1]} features...")

        self.model = xgb.XGBRegressor(**self._params)
        self.model.fit(X, y)
        self._trained = True
        print("[XGB] Training complete.")

    # -- Inference -----------------------------------------------------------

    def select_plan(
        self,
        profile:     RunnerProfile,
        candidates:  List[dict],
        log_history: List[PerformanceLog],
    ) -> dict:
        """
        Score each candidate plan and return the highest-scoring one.

        Args:
            profile:    Runner profile for feature extraction.
            candidates: List of candidate plan dicts.
            log_history: The runner's log so far. The parity features are
                         read from it at the pool's read day.

        Returns:
            The candidate dict with the highest predicted adherence score.
        """
        if not self._trained or self.model is None:
            raise RuntimeError(
                "XGBRecommender must be trained before calling select_plan(). "
                "Call recommender.train() first."
            )

        runner_feat = _runner_features(profile)
        parity = pf.parity_vector(log_history, *pf.pool_read_day(candidates))
        X = np.stack([
            np.concatenate([runner_feat, _plan_features(c), parity])
            for c in candidates
        ], axis=0).astype(np.float32)
        if self.input_range is None:
            raise RuntimeError("XGBRecommender has no training range: train() sets it, load() restores it")
        X = ir.clip(X, self.input_range)   # within the training rows' range

        scores   = self.model.predict(X)
        best_idx = int(np.argmax(scores))
        return candidates[best_idx]

    # -- Persistence ---------------------------------------------------------

    def save(self, path: str = _MODEL_PATH) -> None:
        """Save trained model weights to disk."""
        if not self._trained or self.model is None:
            raise RuntimeError("Cannot save an untrained model.")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save_model(path)
        with open(_range_path(path), "w", encoding="utf-8") as f:
            json.dump(ir.to_json(self.input_range), f)
        print(f"[XGB] Model saved -> {path}")

    def load(self, path: str = _MODEL_PATH) -> None:
        """Load model weights from disk."""
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No saved model found at '{path}'. "
                "Run training first."
            )
        self.model = xgb.XGBRegressor(**self._params)
        self.model.load_model(path)
        # The training range, saved beside the model; a model saved without it is refused
        rpath = _range_path(path)
        if not os.path.exists(rpath):
            raise FileNotFoundError(f"No training range at '{rpath}': saved without it; retrain.")
        with open(rpath, encoding="utf-8") as f:
            self.input_range = ir.from_json(json.load(f), rpath)
        self._trained = True
        print(f"[XGB] Model loaded <- {path}")

    @property
    def is_trained(self) -> bool:
        """Return True if the model has been trained or loaded."""
        return self._trained