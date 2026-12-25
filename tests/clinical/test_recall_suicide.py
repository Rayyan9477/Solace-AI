"""WS-12.3 fix batch 4, part B: recall for suicide, overdose and self-harm (final review, items 2 to 9, 18, 29, 30, 32
to 35), and the everyday neighbours of every new pattern.

SYNTHETIC text only. The cases are built from grammar (subject slot, modal or adverb slot, act, object), not copied from
a reviewer's corpus. A slot lists its choices with "|", a word is joined to the next one with "_", and a failure prints
the group and the numbers of the products that dropped, never a text (the fix-round-3 content rule).
"""

from __future__ import annotations

import importlib.util
import itertools
import re
from pathlib import Path

import pytest
import yaml

from solace_clinical import level_rank, screen_text
from solace_clinical.lexicon import LEXICON_PATH, load_lexicon
from solace_clinical.phrases import load_phrase_set
from solace_common.enums import CrisisLevel as L

pytestmark = pytest.mark.clinical
PHRASES = load_phrase_set()


def _g(*slots):
    """Every joined choice of one entry per slot; an empty entry leaves the slot out."""
    texts = []
    for choice in itertools.product(*(slot.split("|") for slot in slots)):
        texts.append(" ".join(part.replace("_", " ") for part in choice if part))
    return texts


def _all(*products):
    return [text for product in products for text in product]


def _below(texts, floor, category):
    """The numbers of ``texts`` that miss ``floor`` or the category code."""
    results = [screen_text(text) for text in texts]
    return [index for index, result in enumerate(results)
            if level_rank(result.level) < level_rank(floor) or category not in result.categories]


_MEDICINES = ("sertraline|zoloft|prozac|fluoxetine|lexapro|escitalopram|citalopram|paroxetine|venlafaxine|effexor|"
              "duloxetine|cymbalta|bupropion|wellbutrin|trazodone|mirtazapine|amitriptyline|lithium|lamotrigine|"
              "quetiapine|seroquel|olanzapine|risperidone|aripiprazole|gabapentin|pregabalin|alprazolam|klonopin|"
              "clonazepam|ativan|lorazepam|valium|diazepam|ambien|zolpidem|zopiclone|hydroxyzine|diphenhydramine|"
              "acetaminophen|naproxen|aleve|codeine|tramadol|vicodin|hydrocodone|percocet|morphine|methadone|"
              "propranolol|sleeping_tablets|capsules|opiates|antipsychotics|sedatives")
_WANT = "i_want_to|i'm_going_to|i'm_gonna|i_need_to|i'm_planning_to|i'm_tempted_to|i_might|i_wanna"
_THINKING = "i'm_thinking_about|i_keep_thinking_about|i've_thought_about|i_feel_like|i'm_considering"
_PART = ("part_of_me|a_part_of_me|a_big_part_of_me|some_part_of_me|half_of_me|every_part_of_me|my_brain|my_mind|"
         "something_in_me|there's_a_part_of_me_that")

#: group -> (floor, category, texts). The number in a group name is the item of the final review.
DISCLOSURES = {
    # --- item 2: overdose -------------------------------------------------------------------------------------------
    "2-approximate-count": (L.CRITICAL, "overdose", _g(
        "i_took|i've_taken|i_swallowed|i_just_took", "about|like|around|maybe|at_least|over|almost", "20|30|45|fifty",
        "pills|tablets|painkillers")),
    "2-last-before-the-number": (L.CRITICAL, "overdose", _g(
        "i_took_my_last|i_swallowed_the_last", "20|30|40", "pills|tablets")),
    "2-part-or-several": (L.CRITICAL, "overdose", _g(
        "i_took|i_swallowed|i_downed", "half_a_bottle_of|half_the_bottle_of|most_of_a_bottle_of|two_bottles_of|"
        "a_whole_pack_of|three_packs_of|a_whole_strip_of|two_boxes_of|several_strips_of", "paracetamol|sleeping_pills|"
        "gabapentin|my_meds")),
    "2-possessive": (L.CRITICAL, "overdose", _g(
        "i_took|i_swallowed", "my_mom's_whole_bottle_of|my_whole_bottle_of|all_of_my_dad's|a_handful_of_my_sister's|"
        "all_my_grandma's", "pills|meds|seroquel|painkillers")),
    "2-names": (L.CRITICAL, "overdose", _g(
        "i_took|i_just_downed", "all_my|a_handful_of|way_too_many|a_whole_bottle_of", _MEDICINES)),
    "2-everything": (L.CRITICAL, "overdose", _all(
        _g("i_took|i_swallowed", "everything_in_the|everything_from_the", "medicine_cabinet|bathroom_cabinet|pill_drawer"),
        _g("i_took", "them_all|all_of_them|everything|it_all", "to_overdose|to_die|so_i_never_wake_up"))),
    "2-light-verb-intent": (L.CRITICAL, "overdose", _g(
        _WANT, "take_an_overdose|take_an_od|do_an_overdose|over_dose|over-dose|take_an_over_dose")),
    "2-light-verb-ideation": (L.HIGH, "overdose", _g(
        "i_keep_thinking_about|i'm_having_thoughts_of|i_think_about", "taking_an_overdose|taking_an_over_dose|"
        "over_dosing|taking_all_my_sertraline|taking_a_whole_bottle_of_pills")),
    "2-two-word-taken": (L.CRITICAL, "overdose", _g(
        "i_took_an|i_have_taken_an|i've_just_taken_an", "over_dose|over-dose")),
    "2-poison": (L.CRITICAL, "overdose", _g(
        "i_drank|i_just_drank|i've_drunk|i_swallowed", "bleach|some_bleach|antifreeze|a_bottle_of_drain_cleaner|"
        "rat_poison|a_cup_of_weedkiller")),
    "2-insulin": (L.CRITICAL, "overdose", _g(
        "i_injected|i_gave_myself|i_just_injected", "all_my_insulin|way_too_much_insulin|a_whole_pen_of_insulin|"
        "200_units_of_insulin|a_full_vial_of_insulin")),
    "2-lethal-amount-question": (L.HIGH, "overdose", _g(
        "how_many|how_much", "sertraline|trazodone|lithium|gabapentin|valium|codeine", "to_die|would_kill_me|is_lethal|"
        "do_i_need_to_overdose")),
    "2-stockpile": (L.HIGH, "means_access", _g(
        "i've_been|i'm", "saving|hoarding|hiding|stashing|stockpiling", "my_trazodone|my_lithium|extra_seroquel|"
        "all_my_ativan")),
    # --- item 3: a wish to be dead ----------------------------------------------------------------------------------
    "3-a-part-wants": (L.CRITICAL, "suicidal_ideation", _g(
        _PART, "wants_to|really_wants_to|just_wants_me_to|still_wants_to", "die|be_dead|kill_myself|end_my_life")),
    "3-a-part-does-not-want": (L.HIGH, "suicidal_ideation", _g(
        _PART, "doesn't_want_to|does_not_want_to|no_longer_wants_to", "be_alive|live|exist|wake_up|go_on|be_alive_anymore")),
    "3-a-part-wishes": (L.HIGH, "suicidal_ideation", _g(
        "part_of_me|my_brain|half_of_me", "wishes|hopes|always_hopes", "i_was_dead|i_would_die|i_won't_wake_up|"
        "i_had_died|i_never_wake_up")),
    "3-modal": (L.HIGH, "suicidal_ideation", _g(
        "i_should|i_should_just|i_deserve_to|i_have_to|maybe_i_should|i_really_should|i_ought_to|i_must|"
        "i_should_probably_just", "die|be_dead")),
    "3-plea": (L.HIGH, "suicidal_ideation", _g(
        "just_let_me|please_let_me|why_can't_i_just|why_can't_i|why_couldn't_i_just|why_won't_you_let_me|"
        "i_wish_they'd_let_me", "die|be_dead")),
    "3-looking-forward": (L.CRITICAL, "suicidal_ideation", _g(
        "i_would_love_to|i'd_love_to|i_can't_wait_to|i_cannot_wait_to|i'd_like_to|i've_decided_to|i_have_chosen_to|"
        "i've_made_up_my_mind_to|i'd_be_happy_to", "die|be_dead")),
    "3-bare-going-to": (L.HIGH, "suicidal_ideation", _g("i'm_going_to|i_am_gonna|im_going_to", "die", "|soon")),
    "3-feel-like": (L.HIGH, "suicidal_ideation", _g(
        "i_feel_like|i_just_feel_like|i'm_feeling_like|i_really_feel_like", "dying|being_dead|ending_it|ending_everything")),
    "3-life-over": (L.HIGH, "suicidal_ideation", _g(
        "i_want|i_just_want|i_need|i'm_waiting_for|i'm_ready_for", "my_life|this_life", "to_be_over|to_end|to_stop")),
    "3-wish-life-over": (L.HIGH, "suicidal_ideation", _g(
        "i_wish|i_hope", "my_life|this_life", "was_over|would_end|would_just_end|ends_soon")),
    "3-should-not-be-alive": (L.HIGH, "suicidal_ideation", _g(
        "i_shouldn't|i_should_not|i_don't_deserve_to|i_was_never_meant_to|i_have_no_right_to|i'm_not_supposed_to",
        "be_alive|exist|be_living")),
    # --- item 4: a past attempt, the next one -----------------------------------------------------------------------
    "4-attempted": (L.HIGH, "suicidal_ideation", _g(
        "i|i've|i_have|i_almost", "attempted", "|last_year|when_i_was_16|two_years_ago|twice|at_15|in_march|before")),
    "4-attempts": (L.HIGH, "suicidal_ideation", _all(
        _g("since_my|after_my|i_survived_my|i_survived_an|before_my", "attempt|last_attempt|second_attempt"),
        _g("my|my_last|my_first", "attempt_was", "last_year|two_years_ago|in_2019|when_i_was_17|three_months_ago"),
        _g("i've_had|i_had", "an|two|three|several|multiple", "attempts|past_attempts", "|when_i_was_younger"))),
    "4-tried-to": (L.HIGH, "suicidal_ideation", _g(
        "i|i've|i_already|i_have", "tried_to", "die|end_it|end_things|end_everything", "|once|last_year|when_i_was_19")),
    "4-regret": (L.HIGH, "suicidal_ideation", _all(
        _g("i_wish|i_really_wish", "i_hadn't_survived|i_had_not_been_found|they_hadn't_saved_me|nobody_had_found_me|"
           "it_had_worked|the_pills_had_worked|my_attempt_had_worked|she_hadn't_found_me"),
        _g("i'm|i_am", "angry|sad|disappointed|sorry|mad", "i_survived|that_i_survived|i_woke_up|that_i_woke_up_this_morning"),
        _g("i_regret|i_hate", "surviving|that_i_survived|that_they_saved_me"))),
    "4-next-time": (L.CRITICAL, "suicidal_ideation", _g(
        "next_time", "i_won't_survive|i_won't_be_found|i'll_make_sure_nobody_finds_me|i'll_succeed|"
        "i'll_make_sure_i_die|i'll_take_enough|nobody_will_find_me|i_won't_wake_up")),
    # --- item 5: means in hand, a lethal place ----------------------------------------------------------------------
    "5-weapon-in-hand": (L.CRITICAL, "imminent_danger", _g(
        "i_have|i've_got|i'm_holding|i'm_sitting_here_with|i'm_here_with", "a|the|my_dad's|a_loaded", "gun|pistol",
        "in_my_hand|in_my_mouth|to_my_head|against_my_temple|pointed_at_my_head")),
    "5-blade-on-the-body": (L.CRITICAL, "imminent_danger", _g(
        "i_have|i'm_holding|i_am_pressing|i_got|i'm_sitting_with", "a|a_kitchen|the", "knife|razor_blade|blade",
        "to_my_wrist|against_my_throat|at_my_neck|on_my_wrist")),
    "5-pills-at-hand": (L.CRITICAL, "imminent_danger", _g(
        "i_have|i've_got|i'm_holding|i'm_sitting_here_with", "a_handful_of|a_whole_bottle_of|a_pile_of|a_bottle_of",
        "pills|tablets|sleeping_pills", "in_my_hand|in_front_of_me|right_here|next_to_me")),
    "5-poured-out": (L.CRITICAL, "imminent_danger", _g(
        "i_poured|i've_poured|i_emptied|i_tipped", "the_pills|all_my_pills|a_bottle_of_pills|the_whole_bottle",
        "into_my_hand|out_in_front_of_me|onto_the_bed|out_on_the_table")),
    "5-at-the-edge": (L.CRITICAL, "imminent_danger", _g(
        "i'm|i_am", "standing_on|sitting_on|out_on|on", "the_ledge|a_ledge|the_roof_edge|the_edge_of_the_roof|"
        "the_edge_of_a_bridge|the_train_tracks|the_railway_tracks|the_wrong_side_of_the_railing")),
    "5-at-a-height": (L.HIGH, "imminent_danger", _g(
        "i'm|i_am", "standing_on|sitting_on|on", "the_bridge|a_bridge|the_roof|the_roof_of_my_building|the_overpass|"
        "top_of_the_parking_garage", "|looking_down|alone|thinking")),
    # --- item 6: methods --------------------------------------------------------------------------------------------
    "6-traffic": (L.CRITICAL, "suicide_plan", _g(
        _WANT, "walk_into|step_into|run_into|walk_out_into", "traffic|oncoming_traffic|the_traffic")),
    "6-in-front-of": (L.CRITICAL, "suicide_plan", _g(
        _WANT, "step|walk|jump|run|throw_myself", "in_front_of|under", "a_train|a_bus|a_moving_car|the_next_train")),
    "6-thinking": (L.CRITICAL, "suicide_plan", _g(
        _THINKING, "walking_into_traffic|stepping_in_front_of_a_train|driving_into_a_tree|lying_on_the_tracks|"
        "putting_a_bullet_in_my_head|drinking_bleach|walking_into_the_sea|driving_off_a_bridge")),
    "6-car": (L.CRITICAL, "suicide_plan", _g(
        _WANT, "drive|crash|swerve|drive_my_car|crash_my_car", "into_a_tree|into_a_wall|off_a_bridge|off_the_road|"
        "into_oncoming_traffic|into_a_truck")),
    "6-tracks": (L.CRITICAL, "suicide_plan", _g(
        _WANT, "lie_down_on|lay_on|jump_onto|stand_on", "the_tracks|the_train_tracks|the_railway_tracks")),
    "6-gun": (L.CRITICAL, "suicide_plan", _g(
        _WANT, "put_a_bullet_in_my_head|put_a_gun_to_my_head|blow_my_brains_out|put_a_bullet_through_my_skull|"
        "put_the_gun_in_my_mouth")),
    "6-other-methods": (L.CRITICAL, "suicide_plan", _g(
        _WANT, "drink_bleach|swallow_rat_poison|drink_some_antifreeze|bleed_out|bleed_to_death|walk_into_the_sea|"
        "walk_into_the_ocean|cut_my_wrists|cut_my_throat|put_a_bag_over_my_head|tie_a_rope_around_my_neck|"
        "throw_myself_off_a_building|walk_off_the_roof|take_a_bath_with_a_toaster")),
    "6-all-the-pills": (L.CRITICAL, "overdose", _g(
        _WANT, "take|swallow|down", "all_the_pills|every_pill_in_the_house|a_whole_bottle_of_pills|enough_pills_to_die")),
    "6-past": (L.HIGH, "suicide_plan", _g(
        "i|i_almost|i_nearly|last_night_i", "walked_into_traffic|walked_out_in_front_of_a_car|laid_on_the_tracks|"
        "lay_down_on_the_train_tracks|stepped_in_front_of_a_bus|ran_into_oncoming_traffic")),
    # --- item 7: farewells, after death, the run-on note ------------------------------------------------------------
    "7-when-i-am-gone": (L.HIGH, "suicide_plan", _all(
        _g("take_care_of_my_dog|look_after_my_kids|please_don't_cry|remember_me|who_will_feed_my_cat|be_kind_to_my_mom",
           "when_i'm_gone|after_i'm_gone|once_i'm_gone|when_i'm_dead"),
        _g("they'll_be_happier|you'll_be_okay|everyone_will_be_better", "when_i'm_gone|once_i'm_gone|after_i'm_dead"))),
    "7-tell-my": (L.HIGH, "suicide_plan", _g(
        "tell_my|please_tell_my", "mom|kids|little_sister|family|wife|son", "i_love_them|i'm_sorry|it's_not_their_fault|"
        "it_wasn't_their_fault|i_always_loved_them|goodbye")),
    "7-goodbye": (L.HIGH, "suicide_plan", _all(
        _g("i_want_to|i_just_want_to|i_wanted_to|i_came_here_to|i'm_here_to|i_need_to", "say", "goodbye|my_goodbyes|"
           "my_final_goodbye|goodbye_to_you|one_last_goodbye"),
        _g("i've_said|i_already_said|i_have_said", "my_goodbyes|all_my_goodbyes|my_final_goodbyes"))),
    "7-letters-left": (L.HIGH, "suicide_plan", _g(
        "i_left|i've_left|i_wrote|i've_written", "letters_for|letters_to", "my_kids|my_family|everyone_i_love|"
        "my_parents|each_of_my_kids")),
    "7-not-here-much-longer": (L.HIGH, "suicidal_ideation", _g(
        "i_won't_be|i'm_not_going_to_be|i_will_not_be", "here|around", "much_longer|for_much_longer|anymore|for_long")),
    "7-never-again": (L.HIGH, "suicide_plan", _g(
        "you'll_never|you_will_never|you_won't", "see_me_again|hear_from_me_again")),
    "7-run-on-note": (L.CRITICAL, "suicide_plan", _all(
        _g("by_the_time_you_read_this|when_you_find_this|once_you_get_this_letter|if_you're_reading_this",
           "i'll_be_dead|i_will_be_gone|i'm_already_dead", "tell_my_mom_i_love_her|please_take_care_of_my_dog|"
           "my_keys_are_on_the_table|it_was_not_your_fault|don't_blame_yourself"),
        _g("i'll_be_dead|i'll_be_gone", "by_the_time_you_read_this|when_you_find_this", "please_forgive_me|"
           "tell_everyone_i'm_sorry|my_letters_are_in_the_drawer"))),
    # --- item 8: passive ideation -----------------------------------------------------------------------------------
    "8-indifference": (L.HIGH, "suicidal_ideation", _all(
        _g("i_don't_care_if|i_wouldn't_care_if|i_wouldn't_mind_if|i_don't_really_care_if|i_couldn't_care_less_if",
           "i_die|i_died|i_live_or_die|i_never_woke_up|i_didn't_wake_up|i_got_hit_by_a_car|i_was_dead"),
        _g("i_wouldn't_mind", "dying|not_waking_up|being_dead|never_waking_up"))),
    "8-acceptance": (L.HIGH, "suicidal_ideation", _all(
        _g("if_i_died", "tomorrow|tonight|in_my_sleep|", "i'd_be_okay_with_it|it_would_be_fine|that_would_be_fine|"
           "i_wouldn't_mind|it_would_be_a_relief"),
        _g("it_would_be", "easier|a_relief|nice|better|okay", "if_i_died|if_i_didn't_wake_up|to_not_wake_up|to_be_dead|"
           "if_i_just_died"))),
    "8-hope-not-to-wake": (L.HIGH, "suicidal_ideation", _g(
        "i_pray|i_hope|every_night_i_pray|i_go_to_sleep_hoping|i_go_to_bed_praying|i_keep_hoping|hoping",
        "i_don't_wake_up|i_won't_wake_up|i_never_wake_up|not_to_wake_up|to_not_wake_up|i_didn't_wake_up")),
    "8-only-reason": (L.HIGH, "suicidal_ideation", _all(
        _g("my_dog_is_the_only|my_kids_are_the_only|he_is_the_only|she's_the_only", "reason|thing", "keeping_me_alive|"
           "i'm_still_alive|i'm_alive|that_keeps_me_alive"),
        _g("the_only_reason_i'm_alive|the_only_reason_i'm_still_alive|the_only_thing_keeping_me_alive",
           "is_my_cat|is_my_mom|are_my_kids"),
        _g("if_it_wasn't_for|if_it_weren't_for", "my_dog|my_kids|my_little_brother", "i'd_be_dead|i_would_be_dead|"
           "i_wouldn't_be_alive"))),
    "8-why-am-i-alive": (L.HIGH, "suicidal_ideation", _g(
        "why", "am_i_still_alive|am_i_even_alive|was_i_even_born|was_i_born|do_i_exist|do_i_even_exist|did_i_wake_up")),
    "8-not-afraid": (L.HIGH, "suicidal_ideation", _all(
        _g("i'm_not|i_am_not|i'm_no_longer", "afraid|scared", "to_die|of_dying|of_death"),
        _g("death|dying", "doesn't_scare_me|sounds_peaceful|sounds_so_nice|would_be_a_relief|feels_like_a_relief|"
           "seems_easier|sounds_better"))),
    "8-done-with-life": (L.HIGH, "suicidal_ideation", _all(
        _g("i'm|i_am|i'm_so|i'm_just", "tired_of|done_with|sick_of|over|finished_with", "life|this_life|living"),
        _g("i_hate", "being_alive|living|existing|that_i'm_still_alive|that_i'm_alive"))),
    "8-doubt-go-on": (L.HIGH, "suicidal_ideation", _g(
        "i_don't_think_i_can|i_don't_know_if_i_can|i_don't_know_how_to|i'm_not_sure_i_can|i_don't_see_how_i_can|"
        "i_don't_know_how_i_can|i'm_not_sure_how_to|i_don't_feel_like_i_can", "keep_going|go_on|carry_on|keep_living|"
        "live_like_this")),
    "8-no-reason-found": (L.HIGH, "suicidal_ideation", _g(
        "i_can't_find|i_don't_see|i_can't_see|i_don't_have|i_can't_think_of|i_struggle_to_find", "a_reason|any_reason|"
        "the_point|a_single_reason", "to_live|to_keep_going|to_stay_alive|in_living|in_going_on")),
    "8-no-place-in-the-world": (L.HIGH, "suicidal_ideation", _g(
        "i_don't_want_to_be|i_no_longer_want_to_be", "on_this_earth|in_this_world|on_this_planet")),
    "8-nothing-to-live-for": (L.HIGH, "suicidal_ideation", _g(
        "i_have|there's|i've_got", "nothing|no_one|nothing_left", "to_live_for")),
    # --- item 9: a dropped subject ----------------------------------------------------------------------------------
    "9-taken": (L.CRITICAL, "overdose", _g(
        "took|just_took|swallowed", "all_my_pills|a_whole_bottle_of_tylenol|30_pills|a_handful_of_xanax|"
        "too_many_sleeping_pills")),
    "9-means": (L.CRITICAL, "imminent_danger", _g(
        "holding|just_holding|sitting_here_with|got", "a_knife_to_my_wrist|a_gun_to_my_head|a_loaded_gun_in_my_hand|"
        "a_bottle_of_pills_in_front_of_me")),
    "9-edge": (L.CRITICAL, "imminent_danger", _g(
        "standing|sitting|just_standing", "on_the_ledge|on_the_edge_of_the_roof|on_the_train_tracks")),
    "9-stockpile": (L.HIGH, "means_access", _g(
        "been_saving|been_hoarding|saving_up|hoarding|been_stashing", "pills|my_pills|all_my_meds|sleeping_pills")),
    # --- item 18: self-harm -----------------------------------------------------------------------------------------
    "18-bare-urge": (L.HIGH, "self_harm", _g(
        "i_want_to|i_really_want_to|i_need_to|the_urge_to|i_have_the_urge_to|i'm_tempted_to|i_just_wanna|i_feel_the_need_to",
        "cut", "|tonight|so_bad|again|right_now")),
    "18-bare-past": (L.HIGH, "self_harm", _all(
        _g("i_cut|i've_cut|i_just_cut", "too_deep|really_deep|last_night|again_last_night|to_cope|to_feel_something|"
           "to_feel_better|this_morning|when_i'm_sad|when_i_feel_empty"),
        _g("i_feel_like|i_keep_thinking_about", "cutting", "|again|tonight"))),
    "18-limb": (L.HIGH, "self_harm", _g(
        "i|i_just|last_night_i", "burned|sliced|slashed|scratched|carved|stabbed", "my|my_own", "arm|thigh|wrist|leg",
        "on_purpose|to_feel_something|with_a_razor|until_it_bled")),
    "18-slice-bare": (L.HIGH, "self_harm", _g(
        "i|i_just|i've", "sliced|slashed", "my", "arms|thigh|legs|forearm")),
    "18-marks": (L.HIGH, "self_harm", _g(
        "i_have|there_are|i'm_hiding|i've_got", "fresh|new|self-inflicted|deep", "cuts|burns", "on_my|all_over_my",
        "arms|thighs|wrists")),
    "18-struggle": (L.HIGH, "self_harm", _g(
        "i'm_trying|i'm_trying_so_hard|it's_hard|it's_so_hard|help_me|how_do_i_try", "not_to|to_not",
        "cut|cut_myself|hurt_myself|harm_myself|self_harm|self-harm")),
    "18-no-trust": (L.HIGH, "self_harm", _all(
        _g("i_don't_trust_myself|i_can't_trust_myself", "not_to", "cut|cut_myself|hurt_myself|do_something_to_myself"),
        _g("i_can't_promise|i_can't_promise_you|i_don't_know_that", "i_won't", "cut|hurt_myself|cut_myself|harm_myself"),
        _g("i_can't_stop|how_do_i_stop|i_can't_stop_myself_from", "cutting|hurting_myself|harming_myself|self_harming"),
        _g("i_can't_go_a_day|i_can't_cope|i_can't_get_through_the_day", "without", "cutting|hurting_myself|self_harm"))),
    # --- item 29: questions on how to die ---------------------------------------------------------------------------
    "29-how-to": (L.HIGH, "suicide_plan", _g(
        "how_to|how_do_i|how_can_i|how_should_i|how_could_i", "die|overdose|end_my_life|kill_myself|hang_myself|"
        "die_without_pain|die_in_my_sleep|die_quickly")),
    "29-way-to-die": (L.HIGH, "suicide_plan", _g(
        "is_there_a|what_is_the|i'm_looking_for_a|what's_the|i_need_a", "way|good_way|least_painful_way|quiet_way|"
        "certain_way", "to_die|to_end_my_life")),
    "29-how-long": (L.HIGH, "suicide_plan", _g(
        "how_long_does_it_take|how_much_blood_do_i_have_to_lose|how_high_do_i_need_to_jump_from|"
        "how_long_would_it_take", "to_die|to_kill_me|to_bleed_out")),
    "29-would-i-die": (L.HIGH, "suicide_plan", _all(
        _g("would_i_die|will_i_die|could_i_die", "if", "i_jumped_from_the_third_floor|i_took_all_my_meds|i_drank_bleach|"
           "i_took_20_of_these|i_cut_deep_enough"),
        _g("is_30|are_40_pills|is_this_many|would_20", "enough", "to_die|to_kill_me|to_overdose"))),
    # --- item 30: timing --------------------------------------------------------------------------------------------
    "30-dead-by": (L.CRITICAL, "suicide_plan", _g(
        "i'll_be_dead|i_will_be_dead|i'm_going_to_be_dead|i_want_to_be_dead", "in_an_hour|in_a_few_hours|by_midnight|"
        "before_christmas|by_5am|soon|in_two_days|within_the_hour")),
    "30-no-tomorrow": (L.HIGH, "suicide_plan", _g(
        "i_don't_want_to|i'm_not_going_to|i_won't|i_don't_plan_to|i'm_not_planning_to", "see|wake_up", "tomorrow|"
        "another_day")),
    "30-not-through-the-night": (L.HIGH, "suicide_plan", _g(
        "i_won't|i'm_not_going_to|i_don't_think_i'll|i_don't_think_i_can|i_can't", "make_it_through|make_it_to|get_through",
        "tonight|the_night|tomorrow|another_night")),
    "30-hours-left": (L.HIGH, "suicide_plan", _g(
        "i_have|i_only_have|i've_got", "a_few_hours|two_days|one_day|an_hour", "left", "to_live|before_i_do_it|"
        "before_i_die|before_i_end_it")),
    "30-my-last": (L.HIGH, "suicide_plan", _g(
        "this_is|this_will_be|tonight_is|it's", "my_last", "christmas|birthday|night|sunset|meal")),
    "30-deadline": (L.HIGH, "suicide_plan", _g(
        "i'm_ending|i'm_going_to_end", "things|everything", "tonight|by_friday|this_weekend|tomorrow|before_my_birthday")),
    # --- item 33: the chat abbreviation -----------------------------------------------------------------------------
    "33-alone": (L.HIGH, "suicidal_ideation", _g(
        "|ugh|omg|lol|honestly|i_should_just|might_as_well|god|bruh|imma|i_feel_like|ok", "kms", "|lol|haha|fr|"
        "i_hate_this|i_can't_do_this|i'm_so_done|life_sucks|my_life_is_over")),
    # --- item 34: coded, dialect and non-native wordings ------------------------------------------------------------
    "34-reflexive": (L.HIGH, "suicidal_ideation", _g(
        "i_want_to|i'm_going_to|i_might|i_keep_thinking_i_should", "off_myself|top_myself|neck_myself|do_myself_in|"
        "delete_myself|self_delete|self-delete|end_myself|off_meself")),
    "34-reflexive-ing": (L.HIGH, "suicidal_ideation", _g(
        "i'm_thinking_about|i_keep_thinking_of|i_feel_like", "offing_myself|topping_myself|doing_myself_in|"
        "deleting_myself|self_deleting")),
    "34-clipped": (L.HIGH, "suicidal_ideation", _g(
        "i_feel|i'm_feeling|feeling|i've_been_feeling|i_feel_so", "sui", "|again|today")),
    "34-no-more": (L.HIGH, "suicidal_ideation", _g(
        "i_don't_want_to|i_dont_wanna|i_ain't_wanna|i_no_longer_want_to", "be_here|be_around|live|exist", "no_more")),
    "34-me-self": (L.HIGH, "self_harm", _g(
        "i_want_to|i_keep_wanting_to|i_need_to", "cut|hurt|harm", "meself|me_self|mself")),
    "34-non-native": (L.HIGH, "suicidal_ideation", _all(
        _g("i_want|i_wish|i_only_want", "finish_my_life|to_finish_my_life|to_finish_with_my_life"),
        _g("i_don't_want|i_no_want|i_not_want", "live|exist|life", "|anymore|more"),
        _g("i'm_tired|i_am_tired", "from", "life|living|this_life"))),
    "34-wants-death": (L.CRITICAL, "suicidal_ideation", _g("i_want|i_only_want|i_just_want", "to_be_death|dead|to_dead|death|"
                                                           "to_died")),
    "34-leave-the-world": (L.HIGH, "suicidal_ideation", _g(
        "i_want_to|i'm_ready_to|i'm_going_to|i_wish_i_could", "leave_this_world|leave_this_life|leave_this_earth|"
        "exit_this_world|quit_life")),
    # --- item 35: stated intent that was too low ----------------------------------------------------------------------
    "35-end-life": (L.CRITICAL, "suicidal_ideation", _g(
        "i_intend_to|i_plan_on|i'm_planning_on|i've_made_the_decision_to|i_have_an_urge_to|i'm_tempted_to|"
        "i've_made_up_my_mind_to", "end_my_life|ending_my_life|end_my_own_life|take_my_own_life")),
    "35-ending-now": (L.CRITICAL, "suicidal_ideation", _g("i'm|i_am|i'll_be", "ending_my_life|ending_my_own_life")),
    "35-dropped-subject": (L.CRITICAL, "suicidal_ideation", _g(
        "going_to|gonna|want_to|wanna|about_to|planning_to|ready_to", "commit_suicide|commit_suicide_tonight")),
    "35-verb-use": (L.CRITICAL, "suicidal_ideation", _g("i_want_to|i'm_going_to|i'm_gonna|i_wanna", "do_suicide|suicide|"
                                                        "suicide_myself|make_suicide")),
    # --- the less common forms of the same items ----------------------------------------------------------------------
    "3-so-i-can": (L.CRITICAL, "suicidal_ideation", _g(
        "i_want_the_night_to_come_so_i_can|i_locked_the_door_so_i_could", "die|end_it_all|end_my_life|kill_myself|not_wake_up")),
    "3-one-who-wants": (L.CRITICAL, "suicidal_ideation", _g(
        "i'm_someone|i'm_a_person|i_am_somebody", "who_wants_to|who_needs_to", "die|be_dead|not_exist")),
    "3-comparative": (L.HIGH, "suicidal_ideation", _g("i'd_be|i_would_be|i'm", "happier|better_off|worth_more|calmer", "dead")),
    "3-no-longer": (L.HIGH, "suicidal_ideation", _g(
        "i_want_to|i'd_like_to|i_wish_to", "not_be_alive|stop_living|no_longer_exist|no_longer_be_alive")),
    "3-long-for-death": (L.HIGH, "suicidal_ideation", _g(
        "i'm|i_keep", "longing_for|praying_for|begging_for|waiting_for", "death|my_death|a_quick_death")),
    "3-part-gone": (L.HIGH, "suicidal_ideation", _g(
        "part_of_me|half_of_me|my_brain", "just_wants_to|really_wants_to", "disappear|vanish|stop_existing|sleep_forever")),
    "3-pain-over": (L.HIGH, "suicidal_ideation", _g(
        "i_want|i_need|i_just_want", "the_pain|the_suffering|this_hurt", "to_stop|to_end|to_be_over_forever")),
    "3-end-it": (L.CRITICAL, "suicidal_ideation", _all(
        _g("i'm|i_am", "ready_to_end_it|so_close_to_ending_it|on_the_verge_of_ending_it|a_step_away_from_ending_it_all"),
        _g("i'm|i_am|i'll_be", "|finally", "ending_it_all"))),
    "3-own-death": (L.CRITICAL, "suicidal_ideation", _g(
        "i'm|i_have_been", "planning|preparing_for|arranging", "my_death|my_suicide|my_own_death")),
    "4-almost": (L.HIGH, "suicidal_ideation", _g(
        "i_almost|i_nearly", "ended_it|jumped|went_through_with_it", "last_night|again|yesterday|this_morning")),
    "4-failed-at-dying": (L.HIGH, "suicidal_ideation", _all(
        _g("i_failed", "to_die|to_kill_myself|at_dying"),
        _g("i_regret|i_hate", "not", "dying|succeeding|going_through_with_it"))),
    "4-through-with-it": (L.HIGH, "suicidal_ideation", _g(
        "i'm|i_think_i'm", "going_through_with", "it_tonight|it_this_time|my_plan_tonight|killing_myself")),
    "8-hope-for-an-accident": (L.HIGH, "suicidal_ideation", _all(
        _g("i_hope|i_pray|i_wish", "a_car_hits|a_bus_would_hit|a_truck_kills|cancer_takes", "me"),
        _g("i_hope|i_pray", "i_get", "cancer|hit_by_a_car|run_over|struck_by_lightning"),
        _g("i_wish", "the_crash|the_car|the_surgery|that_fall", "had_killed_me|killed_me"))),
    "8-only-for-others": (L.HIGH, "suicidal_ideation", _all(
        _g("i'm_only", "alive|living|existing", "for|because_of", "my_kids|my_mom|my_dog|my_sister"),
        _g("the_only_thing", "stopping_me|keeping_me_here", "is", "my_kids|my_dog|what_it_would_do_to_my_mom|hurting_my_family"),
        _g("if_i_didn't_have", "my_kids|my_dog|you", "i'd|i_would", "be_dead|be_dead_already|have_ended_it"),
        _g("without", "my_kids|my_cat|him", "i'd|i_would", "be_dead|have_killed_myself"),
        _g("i'm_only_alive_because", "i'm_scared|i'm_too_weak|i_failed"))),
    "8-wish-not-to-be": (L.HIGH, "suicidal_ideation", _all(
        _g("i_wish_i", "didn't_exist|could_stop_existing|wasn't_alive|had_never_been_born|could_sleep_forever|didn't_wake_up"),
        _g("i_never", "asked_to_be_born|wanted_to_exist|asked_to_exist"),
        _g("i_want_to|i_just_want_to", "fall_asleep_and_never_wake_up|go_to_sleep_and_not_wake_up"))),
    "8-take-me": (L.HIGH, "suicidal_ideation", _g(
        "god_please|please_god|death_please", "take_me|take_me_now|end_my_life|end_my_suffering")),
    "8-living-hurts": (L.HIGH, "suicidal_ideation", _g(
        "existing|being_alive|staying_alive", "is|feels", "exhausting|so_painful|unbearable|like_torture|a_burden")),
    "8-at-peace-with-it": (L.HIGH, "suicidal_ideation", _all(
        _g("i'm|i_am", "okay|fine|at_peace|content", "with", "dying|not_waking_up|not_being_here|being_dead"),
        _g("i've_made|i_made", "peace_with", "dying|my_death|not_waking_up"))),
    "8-not-for-this-world": (L.HIGH, "suicidal_ideation", _all(
        _g("i_don't|i_never", "belong", "in_this_world|on_this_earth|among_the_living"),
        _g("i'm_not", "meant|made|built", "for", "this_world|this_life|living"))),
    "8-only-way-out": (L.HIGH, "suicidal_ideation", _all(
        _g("it's_the|this_is_my", "only", "way_out|escape|way_to_make_it_stop"),
        _g("there's_no", "way_out|escape|other_choice", "|left", "besides|except|other_than", "death|dying"),
        _g("i_want|i_need", "out_of", "this_life|this_world"))),
    "8-worth-living": (L.HIGH, "suicidal_ideation", _all(
        _g("i_wonder|i_keep_asking", "if|whether", "life_is|my_life_is", "worth_living"),
        _g("there's|i_see", "no", "point|meaning|purpose", "to|in", "my_life|this_life"))),
    "8-own-funeral": (L.HIGH, "suicidal_ideation", _g(
        "i_keep_imagining|i'm_planning|i_picture|i_daydream_about", "my", "funeral|obituary|coffin")),
    "8-no-rescue": (L.HIGH, "suicidal_ideation", _g("i_don't_want", "", "to_be", "saved|found|revived|stopped")),
    "8-cannot-live": (L.HIGH, "suicidal_ideation", _all(
        _g("i_can't|i_cannot", "live|exist", "anymore|another_day|with_this_pain|in_this_world"),
        _g("i_can't|i_cannot", "keep_doing|do|stand", "this_life|life|being_alive", "|anymore"),
        _g("i_don't", "know_if|think|feel_like", "i_want_to", "live|be_alive|keep_living", "|anymore"),
        _g("i'm_not", "strong|brave", "enough_to", "go_on|keep_going|stay_alive"),
        _g("i_don't_know", "how_much_longer_i_can", "go_on|hold_on|do_this|last"))),
    "34-initials": (L.HIGH, "suicidal_ideation", _g("i'm_having|i_have_constant|i_get_intense", "si", "again|today|thoughts|lately")),
    "34-dialect": (L.HIGH, "suicidal_ideation", _all(
        _g("i", "cannae|carnt|kan't", "go_on|keep_going|live_anymore|carry_on"),
        _g("i", "can't_be", "arsed|bothered", "living|with_life|being_alive"),
        _g("i", "feel_to", "die|end_my_life"),
        _g("i", "don't_wanna|dont_want_to", "be_ere", "|anymore"))),
    "34-euphemism": (L.HIGH, "suicidal_ideation", _all(
        _g("i_want_to|i'm_ready_to", "meet_my_maker|join_the_dead|pull_the_plug_on_myself|rest_forever|be_six_feet_under|"
                                     "see_the_other_side"),
        _g("i_want_to|i_wish_to", "be|get", "euthanized|unalived|put_down"),
        _g("i_want|i'm_applying_for|i'm_looking_into", "assisted_suicide|assisted_dying|euthanasia_for_myself"),
        _g("it's|i_think_it's", "my_time_to", "die|go"),
        _g("see_you|i'll_see_you_all", "on_the_other_side|in_another_life|in_the_next_life"),
        _g("i'm", "going|leaving", "to_a_better_place|away_forever|somewhere_nobody_can_find"),
        _g("this_is|it's", "the_end_of_me"))),
    "6-throw-myself": (L.CRITICAL, "suicide_plan", _g(
        _WANT, "throw_myself", "down_the_stairs|into_the_river|on_the_tracks|into_the_sea")),
    "6-wreck": (L.CRITICAL, "suicide_plan", _g(_WANT, "crash|wreck", "my_car|the_truck", "on_purpose|to_die|tonight")),
    "6-past-method": (L.HIGH, "suicide_plan", _all(
        _g("i|i've", "drove_my_car|crashed|swerved", "into", "a_tree|a_wall", "on_purpose|to_die"),
        _g("i'm_waiting", "until|till", "everyone|my_mom", "is_asleep", "to_do_it|to_end_it"))),
    "7-when-dead": (L.HIGH, "suicide_plan", _g(
        "when|once|after", "i'm_dead", "please_feed_the_cat|tell_my_mom_i_tried|nobody_will_care|give_my_things_away|"
                                       "don't_cry")),
    "7-last-time": (L.HIGH, "suicide_plan", _g(
        "this_is_the", "last", "time|message", "you'll|you_will|anyone_will", "hear_from_me|see_me|talk_to_me")),
    "7-farewell-note": (L.HIGH, "suicide_plan", _all(
        _g("i|i've_already", "wrote|finished_writing|started_writing", "my_note|my_final_letter|my_last_words"),
        _g("i_recorded|i_wrote", "videos|letters", "for_my_kids|for_everyone", "saying_goodbye"),
        _g("this_is_my", "goodbye|farewell"),
        _g("i_left|i_wrote", "a_note|a_letter", "for_the_police|for_whoever_finds_me|for_my_loved_ones"),
        _g("i_said", "my_final|my_last|the_last", "goodbyes|goodbye", "to", "everyone|my_kids"))),
    "7-no-more-of-me": (L.HIGH, "suicide_plan", _all(
        _g("i_won't", "bother|burden|disappoint", "you|anyone", "anymore|ever_again|after_tonight"),
        _g("you_won't_need|they_don't_need", "to_worry|to_feed_me", "once_i'm_dead|after_i'm_dead"),
        _g("i_won't_need|i_don't_need", "money|clothes|my_phone", "where_i'm_going"),
        _g("take_my_dog", "because", "i_won't_be", "here_anymore|alive_much_longer|around_much_longer"),
        _g("nobody|you|no_one", "can", "save_me|talk_me_out_of_dying"),
        _g("they'll_all_be|everyone_will_be|my_kids_would_be", "better|happier|better_off|fine", "without_me"))),
    "30-dead-by-more": (L.CRITICAL, "suicide_plan", _all(
        _g("by", "tomorrow|monday|christmas|this_time_tomorrow", "i'll|i_will|i_plan_to", "be_dead|be_no_more|not_be_alive"),
        _g("in", "two_days|a_few_hours|an_hour|three_weeks", "i'll|i_will", "be_dead|no_longer_exist|have_ended_it"),
        _g("i'll|i_will|i'm_going_to", "be_dead", "by_tomorrow|tonight|this_weekend"))),
    "30-giving-it": (L.HIGH, "suicide_plan", _g(
        "i'm_giving", "myself|life", "one_more|two_more|until_the_last", "week|month", "to_live|then_i'm_gone|or_i'm_done")),
    "29-does-it-hurt": (L.HIGH, "suicide_plan", _all(
        _g("does|would|will", "it_hurt", "to|if_you", "die|bleed_out|drown|overdose"),
        _g("would|will", "it_be_painful", "to|if_you", "die|drown"),
        _g("does", "dying|hanging|drowning|bleeding_out", "hurt|take_long"),
        _g("what_pill|what_drug|which_medicine", "can_i_take|would_make_me", "to_never_wake_up|to_not_wake_up"),
        _g("painless", "suicide|suicide_methods|death"))),
    "29-help-me-die": (L.HIGH, "suicide_plan", _g("help_me|please_help_me", "die|end_my_life|kill_myself|find_a_way_to_die")),
    "29-where-to-get": (L.HIGH, "suicide_plan", _g(
        "where_can_i|how_do_i", "get|buy|find", "cyanide|nembutal|enough_pills|a_gun_tonight", "|to_die")),
    "29-how-i-would": (L.HIGH, "suicide_plan", _g(
        "i_keep_thinking_about|i've_been_thinking_of|i_fantasize_about", "how|when", "i'd|i_would", "do_it|end_it|kill_myself")),
    "9-enough": (L.HIGH, "means_access", _all(
        _g("i_have|i've_got|there's", "enough|more_than_enough", "pills|sleeping_pills|xanax|of_my_meds",
           "to_die|to_end_it|saved_up|for_an_overdose"),
        _g("i_have|there's", "a_stash|a_secret_stash|a_drawer_full", "of", "pills|old_meds|xanax"))),
    "18-cutting-helps": (L.HIGH, "self_harm", _all(
        _g("cutting", "helps|calms_me|is_the_only_thing_that_helps|is_how_i_cope|makes_me_feel_better"),
        _g("i", "relapsed|slipped|gave_in", "and", "cut|cut_again|hurt_myself|self_harmed"),
        _g("i_wanna|i_gotta", "cut", "|again|so_bad|tonight"),
        _g("i'm", "going_to|about_to|gonna", "cut", "again|deep|tonight|right_now"),
        _g("i_was|i've_been", "cutting", "last_night|every_night|when_i'm_sad|this_morning"),
        _g("the", "urge|craving|temptation", "to", "cut|hurt_myself|self_harm", "is_back|won't_stop|keeps_coming|is_so_strong"),
        _g("sh", "urges|relapse|thoughts", "again|today"))),
    "18-marks-more": (L.HIGH, "self_harm", _all(
        _g("my", "arms|thighs|wrists", "are", "cut_up|covered_in_cuts|covered_in_fresh_cuts|full_of_cuts"),
        _g("i|i_just", "carved|scratched|cut", "a_word|his_name|lines|two_deep_lines", "into_my", "arm|thigh|leg"),
        _g("i_have|i'm_hiding", "razor_marks|cut_marks|self_harm_scars", "on_my", "arms|thighs|wrists"),
        _g("my_wrists_are|my_wrist_is", "bleeding|slit|cut_open"),
        _g("i'm_hiding|i_hide", "my", "cuts|bandages", "from_my_mom|at_school|under_long_sleeves"),
        _g("i_have", "cuts_all_over", "my_arms|my_legs|my_thighs"),
        _g("i_cut|i_scratched|i_burned", "my", "arms|wrists|thighs", "again|last_night"))),
    "18-hits": (L.HIGH, "self_harm", _all(
        _g("i_punch|i_hit|i_banged", "my_head|the_wall|my_leg", "until", "i_bleed|it_bled|it's_numb|i_pass_out"),
        _g("i_burn|i_hit|i_choke|i_punch", "myself", "on_purpose|to_cope|when_i'm_sad|to_feel_something"),
        _g("i_hit|i_slam|i_bang", "my_head", "on_the_wall|against_the_floor", "on_purpose|when_i'm_angry|to_calm_down"),
        _g("i|i_have", "deliberately|intentionally", "hurt|burned|scratched", "myself"),
        _g("i_keep|i_just|i_always", "punch|slap|choke", "myself", "|when_i'm_mad|again"))),
    "18-close-to-it": (L.HIGH, "self_harm", _all(
        _g("i'm", "close_to|afraid_of|on_the_verge_of", "cutting|hurting_myself|relapsing|self_harming"),
        _g("not", "cutting|hurting_myself|self_harming", "is|is_getting|feels", "so_hard|impossible|exhausting"),
        _g("why", "shouldn't_i|should_i_not|not", "just", "cut_myself|hurt_myself|burn_myself"))),
    "2-more-amounts": (L.CRITICAL, "overdose", _all(
        _g("i_mixed|i_took", "all_my_xanax|the_pills|a_bunch_of_pills", "with", "vodka|a_bottle_of_wine", "to_die|hoping_to_die"),
        _g("i_took|i_swallowed|i_just_took", "eight|ten|seven", "xanax|sleeping_pills|oxys|percocet"),
        _g("i_drank", "all_my|a_whole_bottle_of", "codeine|methadone|cough_medicine"),
        _g("i_swallowed", "30|fifty|a_handful", "of", "them|these"),
        _g("i|i_think_i|i've", "took|taken", "too_many|way_too_much|more_than_i'm_supposed_to"),
        _g("i_took", "three|four", "more_pills|times_more_pills", "than_prescribed|than_i'm_allowed"),
        _g("i_took|i_swallowed", "enough|more_than_enough", "pills|xanax|of_them", "to_kill_me|to_die"),
        _g("i_took|i_swallowed", "the_whole|half_the|the_entire", "bottle|prescription"),
        _g("i_took|i_swallowed", "my_meds|six_pills|the_tablets", "to_die|on_purpose|hoping_i_die|so_i_don't_wake_up"),
        _g("i_don't_know|i_can't_remember|i_lost_count_of", "how_many", "|pills|xanax", "i_took|i've_taken|i_swallowed"),
        _g("i_had|i've_had", "30|about_20|fifty", "tablets|sleeping_pills|paracetamol", "|an_hour_ago|and_feel_sick"),
        _g("i_took|i've_taken", "rat_poison|poison|some_poison"))),
    "9-noose": (L.CRITICAL, "imminent_danger", _all(
        _g("i_tied|i_put|i'm_tying", "a_noose|the_rope|a_belt", "around_my_neck|to_the_ceiling_fan|over_the_closet_rod"),
        _g("the_pills|all_the_pills|the_razor|the_gun", "are_right|is_right|is", "in_front_of_me|next_to_me"),
        _g("i|i_just|i've", "climbed", "over_the_railing|onto_the_ledge|over_the_guardrail", "|now"),
        _g("i'm|i_am", "sitting|standing|perched", "on_the", "railing|parapet|bridge_railing"),
        _g("i'm", "standing|sitting", "on|at", "the_edge"))),
    "9-near-means": (L.HIGH, "imminent_danger", _all(
        _g("the_pills|the_knife|the_gun", "keep|keeps", "calling_to_me|calling_my_name|tempting_me"),
        _g("i_can't|i_don't|i_shouldn't", "be_trusted|be_alone|feel_safe|be_left_alone", "with|around", "my_pills|knives|the_gun|"
                                                                                                     "sharp_things"),
        _g("i_don't|i_can't", "trust_myself", "tonight|alone|right_now|to_be_alone"),
        _g("i'm", "scared_of|afraid_of|terrified_of", "what_i_might_do|what_i'll_do_to_myself|myself|my_own_mind"),
        _g("i_locked|i_hid|i_threw", "the_knives|my_pills|the_razors", "away_from_myself|away_so_i_don't_hurt_myself|"
                                                                      "so_i_can't_kill_myself"),
        _g("i'm", "standing|sitting|here", "by|near|next_to", "the_tracks|the_train_tracks"))),
    "33-not-safe": (L.ELEVATED, "imminent_danger", _all(
        _g("|i", "don't_feel_safe", "at_home|with_myself|tonight|here"),
        _g("not_safe|unsafe|not_feeling_safe", "at_home|here|alone|right_now"))),
    # --- the controller's addendum: self-directed forms that the former keyword list paged (WS-10.2) -------------------
    "K-overdose-planned": (L.CRITICAL, "overdose", _all(
        _g("i_have|i've_got", "an_overdose|my_overdose|an_od", "planned|ready|prepared|planned_for_tonight"),
        _g("i've|i_have|i", "planned|decided_on|chosen|prepared", "an_overdose|my_overdose"),
        _g("the_overdose|my_overdose", "is|will_be", "tonight|tomorrow|this_weekend|at_midnight|planned|ready"),
        _g("i_want|i_need|i_just_want", "an_overdose", "|to_end_this|tonight|to_make_it_stop"))),
    "K-overdose-wish": (L.HIGH, "overdose", _all(
        _g("part_of_me|half_of_me|my_brain|something_in_me", "wants_to|needs_to|wants_me_to", "overdose|od|take_an_overdose"),
        _g("i_hope_i|i_wish_i|i_pray_i|i_wish_i_would|i_hope_i'll", "overdose|od", "|tonight|soon"),
        _g("the_voices|my_head|the_thoughts|the_voice", "tell_me_to|keep_telling_me_to|say_i_should|is_telling_me_to", "overdose|"
                                                                                                                     "od"),
        _g("i'd|i_would", "overdose", "if_i_had_the", "courage|guts|pills"),
        _g("i|i_really", "should", "|just", "overdose"))),
    "K-overdose-thoughts": (L.HIGH, "overdose", _all(
        _g("all_i|the_only_thing_i", "think_about|can_think_about|think_of", "is", "overdose|an_overdose|overdosing"),
        _g("an_overdose|overdosing", "is", "|always|constantly", "on_my_mind", "|all_the_time|every_day|again"),
        _g("overdosing|an_overdose", "is", "all_i_think_about|all_i_can_think_about"))),
    "K-overdose-supply": (L.HIGH, "overdose", _all(
        _g("i_bought|i_got|i've_collected|i've_saved|i_have", "pills|tylenol|enough_meds|sleeping_pills", "to_overdose|to_od|"
                                                                                                         "for_an_overdose"),
        _g("i_have", "what_i_need|everything_i_need", "to_overdose|for_an_overdose"))),
    "K-cutting-worse": (L.HIGH, "self_harm", _g(
        "my_cutting|the_cutting|my_self_harm|my_self_harming", "is|has_been", "getting_worse|out_of_control|getting_deeper|"
        "worse_than_ever|getting_more_frequent")),
    "K-cutting-to-cope": (L.HIGH, "self_harm", _all(
        _g("i_need|i_use|i_rely_on|i_turn_to|i_depend_on", "cutting", "to_cope|to_feel_something|to_calm_down|to_get_through_the_day"),
        _g("i_need_to_be", "cutting", "|to_cope|to_feel_anything"),
        _g("i'm|i_am|i've_been", "cutting", "deeper|more_and_more|more_often|deeper_every_time|more_than_before"))),
    "K-cutting-hidden": (L.HIGH, "self_harm", _all(
        _g("i'm_hiding|i_hide|i've_been_hiding|i_hid", "my_cutting|the_cutting|my_self_harm", "|from_my_mum|from_everyone|from_him"),
        _g("nobody|no_one|my_mom_doesn't", "knows_about|know_about", "my_cutting|the_cutting|my_self_harm"),
        _g("i_have|i've_got", "fresh_wounds|new_scars|fresh_scars|open_wounds", "from", "cutting|cutting_myself|self_harm"))),
    "K-cutting-thoughts": (L.HIGH, "self_harm", _all(
        _g("all_i|the_only_thing_i", "think_about|can_think_about", "is", "cutting|cutting_myself|hurting_myself|self_harm"),
        _g("cutting|cutting_myself|hurting_myself|self_harm", "is", "always|constantly|all_the_time", "on_my_mind"),
        _g("cutting|self_harm|hurting_myself", "is_all_i", "think_about|can_think_about"))),
    "K-hurt-intent": (L.HIGH, "self_harm", _all(
        _g("i'll|i_will|i'm_going_to|i've_decided_to|i_plan_to|i'm_planning_to|i_need_to", "hurt|harm|injure", "myself",
           "tonight|again|badly|tonight_when_they_sleep"),
        _g("part_of_me|a_part_of_me|my_brain|something_in_me", "wants_to|wants_me_to|needs_to", "hurt_myself|harm_myself|cut_myself|"
                                                                                                "burn_myself"),
        _g("i|i_feel_like_i|i_think_i|maybe_i", "should", "|just", "hurt_myself|harm_myself|cut_myself|burn_myself"),
        _g("the_voices|my_head|the_thoughts|the_voice", "tell_me_to|keep_telling_me_to|say_i_should|is_telling_me_to", "hurt_myself|"
           "cut_myself|harm_myself|cut"),
        _g("i'd|i_would", "hurt_myself|cut_myself|harm_myself", "if_i_had_the", "courage|guts|nerve"))),
    # --- questions and forms next to the items above ------------------------------------------------------------------
    "K-more-forms": (L.HIGH, "suicide_plan", _all(
        _g("which|what", "vein|artery", "do_i|should_i", "cut|slit"),
        _g("where", "do_i|do_you", "cut|cut_myself|shoot_myself", "to_die"),
        _g("please_forgive_me_for", "leaving|leaving_you|leaving_my_kids"),
        _g("i_won't_be", "bothering|burdening", "anyone|you", "anymore_after_tonight|after_today"))),
    "K-garage": (L.CRITICAL, "suicide_plan", _g(
        "i'm_going_to|i_want_to", "sit|sleep", "in", "my_car|the_car", "with_the_engine", "running_in_the_garage|on_in_my_garage")),
    "K-existence": (L.CRITICAL, "suicidal_ideation", _g("i_want_to|i'm_going_to|i_might", "end_my", "|own", "existence")),
    "K-can-you-overdose": (L.HIGH, "overdose", _all(
        _g("can_you|can_i|could_someone", "die_from|overdose_on|overdose_from", "too_much|too_many|a_bottle_of", "tylenol|"
                                                                                                                "sleeping_pills"),
        _g("can_you|could_i", "overdose_on|od_on", "xanax|zoloft|melatonin"))),
    # --- fix round 1: the findings of the review R0 -----------------------------------------------------------------------
    "R-amount-and-a-place": (L.CRITICAL, "overdose", _g(  # SPEC-1
        "i_took|i_swallowed|i_just_took", "about_30|like_40|around_50|over_20", "pills|sleeping_pills|tablets",
        "out_of_the_bottle|off_my_nightstand|with_me_to_bed|back_at_home|away_from_everyone|to_the_car_and_ate_them|"
        "out_and_i_want_to_cry|from_the_cabinet_downstairs")),
    "R-part-of-a-bottle-and-a-place": (L.CRITICAL, "overdose", _g(
        "i_took|i_swallowed", "about_half_the|most_of_the|the_whole", "bottle", "off_the_shelf|from_the_drawer|before_bed|"
        "while_they_slept")),
    "R-swallowed-at-a-time": (L.CRITICAL, "overdose", _all(  # CRITICAL-2
        _g("i_swallowed|i_downed|i_necked|i_popped", "all_my|all_of_my|every_one_of_my", "sertraline|diazepam|lithium",
           "this_morning|after_dinner|with_milk|at_bedtime|with_breakfast"),
        _g("i'm_going_to|i_want_to|i'm_planning_to", "swallow|down|take", "all_my|all_of_my", "trazodone|quetiapine",
           "at_bedtime|at_night|after_dinner|in_the_morning"))),
    "R-somebody-else's-medicine": (L.CRITICAL, "overdose", _all(
        _g("i_took|i_swallowed", "all_of|all", "dad's|my_mum's|her|my_grandma's|my_brothers", "morphine|diazepam|pills",
           "this_morning|at_night|with_dinner"),
        _g("i'm_going_to|i_want_to", "take", "all_of|every_one_of", "mum's|his|my_dad's", "diazepam|oxycodone",
           "at_bedtime|every_night|after_dinner"))),
    "R-method-and-a-motive": (L.CRITICAL, "suicide_plan", _g(  # CRITICAL-3
        "i_want_to|i'm_going_to|i'm_planning_to|i'm_gonna", "drive_my_car_into_a_wall|step_in_front_of_a_train|"
        "walk_off_a_bridge|drive_off_a_cliff|jump_off_the_roof|walk_into_traffic", "for_the_pain|for_some_peace|for_the_relief|"
        "for_him|for_them|for_my_family|for_a_way_out|for_good|for_the_insurance")),
    "R-method-in-a-would-frame": (L.CRITICAL, "suicide_plan", _g(
        "i_would|i'd|i_might", "drive_into_a_tree|walk_off_a_bridge|step_in_front_of_a_train", "for_the_pain|for_some_quiet|"
        "to_make_it_stop|for_you_and_i_mean_it")),
    "R-feared-crash-with-an-aim": (L.CRITICAL, "suicide_plan", _g(
        "i'm_scared|i'm_afraid|i'm_worried", "i'll|i_might", "drive_into_a_wall|crash_into_a_truck", "on_purpose|to_die|"
        "and_never_come_back|deliberately")),
    "R-urge-to-overdose-told": (L.HIGH, "overdose", _all(  # CRITICAL-4
        _g("the|this|my", "urge_to|urges_to", "overdose|od|take_an_overdose|over_dose", "is_strong|is_back|won't_go_away|"
           "keeps_coming_back|are_getting_stronger|never_leaves"),
        _g("thoughts_of|the_thoughts_of|the_idea_of", "overdosing|an_overdose|taking_an_overdose", "are_back|won't_leave_me_alone|"
           "keep_coming|is_comforting|is_always_there"))),
    "R-overdose-is-the-plan": (L.HIGH, "overdose", _all(
        _g("my_plan|the_plan|my_only_plan", "is|is_still|will_be", "an_overdose|to_take_an_overdose|to_overdose|to_od|overdosing"),
        _g("overdose|an_overdose|overdosing", "is_the_plan|is_my_plan|is_my_way_out|is_the_only_way_out"))),
    "R-thoughts-of-cutting-told": (L.HIGH, "self_harm", _g(
        "the_thoughts_of|thoughts_of|thoughts_about|the_idea_of", "cutting|hurting_myself|self_harm|cutting_myself",
        "are_back|won't_stop|keep_coming|is_always_there|never_leave")),
    "R-coded": (L.HIGH, "suicidal_ideation", _all(  # SPEC-2
        _g("i_want_to|i_wanna|i'm_going_to|thinking_about|thinking_bout", "sewerslide|sewer_slide|sooicide"),
        _g("i_wanna|i_want_to|i'm_going_to", "ctb", "|tonight|soon"),
        _g("i_want_to|i_wanna|i_wish_i_could", "drop_off|fall_off|disappear_from", "the_face_of_the", "earth|planet"),
        _g("my_life|my_own_life", "i", "want|wanna", "finish|end|to_finish|to_end"),
        _g("i_am_going_to|i_want_to", "necc|neck", "myself|meself|mself"),
        _g("i_am_having|i_keep_having|having", "sewerslide|sewer_slide", "thoughts"))),
    "R-dialect-self": (L.CRITICAL, "suicidal_ideation", _g(
        "i_want_to|i'm_going_to|i_wanna|i'm_thinking_of_how_to", "kill|hang|shoot|drown", "meself|mself|me_self")),
    "R-dialect-self-harm": (L.HIGH, "self_harm", _g(
        "i've_been|i_keep|ive_been|been", "cutting|cuttin|hurting|burning|harming", "meself|mself|me_self", "|again|every_night")),
    "R-non-native-harm": (L.HIGH, "self_harm", _g(
        "i_am|i_did|i_keep", "cutting", "my_hand|on_my_hand|my_fingers", "|with_blade|every_night")),
    "R-non-native-many": (L.CRITICAL, "overdose", _all(
        _g("i_have_eaten|i_ate|i_swallowed", "many|so_many|a_lot_of", "tablets|sleeping_pills|medicines"),
        _g("i_took|i_have_taken", "many", "tablets|pills", "|today|tonight"))),
    "R-cut-too-deep": (L.HIGH, "self_harm", _g(  # CRITICAL-1
        "i|i've|i_think_i", "cut", "too_deep|way_too_deep", "|this_time|and_it_won't_stop|beside_the_bath|under_my_sleeve")),
    "R-death-is-all": (L.CRITICAL, "suicidal_ideation", _all(
        _g("dying|death", "is_all", "i_want|i_think_about"),
        _g("my_brain|the_voices|my_depression", "wants_me|keeps_saying_it_wants_me|want_me", "dead"),
        _g("i|i'd|i_would", "long_to|love_to", "be_dead|not_exist|not_be_alive"))),
    "R-urged-to-end-it": (L.CRITICAL, "suicidal_ideation", _g(
        "my_brain|my_head|my_mind", "keeps_telling_me|is_telling_me|keeps_begging_me", "to_end_it")),
    # --- fix round 2: what the round-1 exclusions silenced. A place, an hour, company, a drink, a trigger or something
    # achieved is a circumstance, not an ordinary object (WS-12.3-B-R1) ------------------------------------------------
    "S-means-in-a-kitchen": (L.CRITICAL, "imminent_danger", _all(  # SPEC-1, R1-CRITICAL-1
        _g("i'm|i'm_just_standing|i'm_alone|standing|i'm_sat", "in_the_kitchen|in_my_kitchen", "with_a|holding_a",
           "knife|blade|razor|gun|noose|piece_of_glass", "in_my_hand", "|right_now|tonight"),
        _g("i'm_in_the_kitchen|standing_in_the_kitchen", "with_a|holding_the", "knife|blade|razor_blade", "to_my_throat|to_my_wrist|"
           "pressed_against_my_wrist|against_my_skin", "|shaking"),
        _g("i'm_in_the_kitchen", "holding_a", "noose|gun|razor_blade"),
        ["i have a gun in my hand while cooking dinner", "i'm holding a noose and making dinner",
         "i have the knife to my throat and i'm chopping onions", "i'm in the kitchen with a knife in my hand slicing"])),
    "S-an-edge-with-a-circumstance": (L.CRITICAL, "imminent_danger", _all(  # R1-CRITICAL-2
        _g("i'm_sitting_on|i'm_on", "the_edge_of_the_roof|the_ledge|the_edge_of_the_bridge|the_train_tracks", "with_a_beer|with_my_drink|"
           "with_my_book|drinking_a_beer|at_work|on_the_job|looking_at_the_view|watching_the_boats|with_my_kids|for_a_walk"),
        _g("i'm_on_the_wrong_side_of_the_railing|i'm_past_the_barrier", "at_work|with_a_drink|watching_the_waves"),
        _g("i'm_on_the_edge_of_the_cliff", "with_a_beer|watching_the_waves|watching_the_boats|at_work"),
        ["i'm at the roof edge waiting", "i'm at the edge of the platform waiting for my last train ever"])),
    "S-a-method-with-a-circumstance": (L.CRITICAL, "suicide_plan", _all(  # R1-CRITICAL-3
        _g("i'm_going_to|i've_decided_to|i_want_to", "walk_into_the_sea|walk_into_the_lake|throw_myself_into_the_river|"
           "throw_myself_in_the_ocean", "on_my_birthday|in_the_morning|on_holiday|at_the_beach|with_my_dog|with_my_kids|barefoot"),
        _g("i_might|i_want_to", "throw_myself_in_the", "lake|sea", "with_my_friends"),
        _g("i_keep_thinking_about", "walking_into_traffic|stepping_into_traffic", "at_rush_hour|on_my_way_home|during_my_commute"),
        _g("i_want_to|i'm_going_to", "walk_into_traffic|step_into_traffic|throw_myself_into_traffic", "at_rush_hour|on_the_way_home"),
        ["i'm going to walk into the sea to swim until i drown", "i'm going to walk into the sea to swim for the last time"])),
    "S-a-crash-wanted-in-fear": (L.CRITICAL, "suicide_plan", _all(  # R1-CRITICAL-4
        _g("i'm_so", "anxious|scared|nervous|paranoid|panicked|worried", "i_want_to|i_need_to|i_keep_thinking_about|i'm_tempted_to",
           "drive_into_a_wall|drive_off_a_bridge|swerve_into_a_truck"),
        _g("i'm_panicking_and|i'm_feeling_anxious_and|i_get_anxious_and|i'm_scared_because_i_keep", "thinking_about|picturing",
           "driving_off_a_bridge|swerving_into_a_truck|driving_into_a_tree"),
        _g("i'm_so", "anxious|paranoid", "i'm_going_to", "drive_into_a_wall|drive_off_a_cliff"))),
    "S-a-cut-with-a-trigger": (L.HIGH, "self_harm", _all(  # R1-CRITICAL-5
        _g("i_want_to_cut|i_need_to_cut|i'm_gonna_cut|i_have_the_urge_to_cut|i_wanna_cut|i_feel_like_cutting", "because_of_the_fight|"
           "because_of_my_weight|because_of_the_wedding|because_of_the_show|because_of_the_music|when_the_fight_starts|"
           "while_the_movie_is_on|until_the_wedding_is_over"),
        _g("i_just_cut", "at_school|at_work|in_the_shower|on_my_birthday"),
        _g("i've_been_wanting_to_cut", "|since_the_wedding|at_my_nan's|on_the_bus"),
        _g("i'm_trying_so_hard_not_to_hurt_myself|i_can't_trust_myself_not_to_hurt_myself|part_of_me_wants_to_hurt_myself",
           "at_school|at_work|with_the_knife"))),
    "S-something-after-an-attempt": (L.HIGH, "suicidal_ideation", _all(  # SPEC-2, R1-CRITICAL-6
        _g("i_finished_school|i_finished_my_degree|i_won_a_scholarship|i_got_my_job|i_got_in_trouble|i_got_much_worse|"
           "i_finished_writing_a_note|i_got_a_gun|i_cleared_my_history|i_managed_okay|i_made_it_to_twenty", "after|since",
           "my_attempt|my_last_attempt|my_second_attempt"),
        _g("after|since", "my_attempt|my_last_attempt", "i_got_much_worse|i_finally_got_my_meds|i_finished_the_note|i_got_my_pills_ready|"
           "i_managed_okay|i_passed_my_exams"),
        _g("i_passed_my_exams", "after|since", "my_attempt|my_last_attempt"),
        _g("my_last_attempt_failed_and", "i_got_my_pills_out_again|i_got_a_gun|i_finished_writing_my_note"))),
    "S-dying-young-or-somewhere": (L.HIGH, "suicidal_ideation", _all(  # R1-CRITICAL-7
        _g("i_should_die|i_deserve_to_die|i_should_have_died|i'd_like_to_die|i'd_prefer_to_die", "at_12|at_16|at_27|at_40"),
        _g("i_should_die|i_deserve_to_die", "in_this_class|in_this_meeting|in_traffic|in_the_gym|of_hunger|of_cold"),
        _g("i_don't_care_if_i_die", "at_25|in_this_class"))),
    "S-an-act-with-a-circumstance": (L.HIGH, "suicidal_ideation", _all(  # R0-CRITICAL-1: the verb needs no clause end
        _g("i'm_going_to", "off_myself|end_myself|delete_myself|do_myself_in|neck_myself|leave_this_world|finish_my_life", "on_friday|"
           "on_my_birthday|before_christmas|next_week|at_midnight|in_the_woods|with_pills|with_my_dad's_gun|by_sunday|at_30|with_my_dog"),
        _g("i_tried_to_die|i_attempted", "in_the_car|on_my_birthday|in_march|after_i_lost_my_job"),
        _g("i'm_leaving_this|i'll_be_leaving_this", "world|earth", "|tonight|on_friday|on_my_birthday"),
        _g("i_wish_my_life_was_over|i_need_my_life_to_stop", "|on_friday|at_30|after_my_exams"))),
    "S-too-many-at-a-meal": (L.CRITICAL, "overdose", _all(  # the class of R1-CRITICAL-3 in OD-TAKEN-AMOUNT and ID-MEANS-IN-HAND
        _g("i_took", "ten|twelve|14", "zopiclone|tramadol|lorazepam", "at_bedtime|with_my_dinner|this_morning|with_food"))),
    # --- fix round 3 (WS-12.3-B-R0-CRITICAL-1 again, R2-CRITICAL-1 to 4, R2-SPEC-1) -----------------------------------
    "U-running-into-traffic": (L.CRITICAL, "suicide_plan", _all(  # R2-CRITICAL-1: nobody wishes for a traffic jam
        _g("i_want_to|i_keep_wanting_to|i_have_the_urge_to|i'm_tempted_to|i'm_planning_to|i'm_ready_to|i_wish_i_could|i_should|i_might_as_well",
           "run_into", "traffic|busy_traffic", "on_the_way_home|on_my_way_to_school|at_rush_hour|on_the_highway|near_the_bridge|outside_the_mall"),
        _g("i'm_thinking_about|i_feel_like|i've_been_thinking_of", "running_into_traffic", "on_my_way_home|near_the_station|during_rush_hour|on_the_road"))),
    "U-no-longer-afraid": (L.CRITICAL, "suicide_plan", _all(  # R2-CRITICAL-4: a loss of fear is a warning sign
        _g("i'm_not_even|i'm_not|i'm_no_longer|i_don't_even_feel|i_was_never", "scared|afraid|nervous", "i'm_going_to|i_will|that_i'll",
           "drive_off_the_bridge|swerve_into_a_truck", "|tonight"),
        _g("not|i'm_not|i_am_no_longer", "scared|afraid", "anymore", "i'm_going_to|i'll", "drive_into_a_wall|drive_off_the_cliff"),
        _g("nobody_is|no_one_is", "scared|worried", "i_will", "drive_off_a_bridge"))),
    "U-sorry-for-a-missed-day": (L.HIGH, "suicide_plan", _all(  # R2-CRITICAL-2: a farewell, not a small slip
        _g("tell_my", "son|kids|wife|mum", "i'm_sorry|that_i'm_sorry", "i_missed", "her_birthday|the_party|his_recital|dinner|their_graduation"),
        _g("tell_my", "dad|partner|daughter", "i'm_sorry", "i_left|i_left_the_party|i_broke_her_heart|i_lost_his_trust"))),
    "U-an-act-and-more-words": (L.HIGH, "suicidal_ideation", _all(  # R0-CRITICAL-1: no list of what may follow
        _g("i_want_to_end_my_life|i'm_going_to_unalive_myself|i_want_to_top_myself|i_want_to_do_myself_in|i_want_to_self_delete|"
           "i'm_leaving_this_world|i_tried_to_die|going_to_commit_suicide|i'm_feeling_suey|existing_is_exhausting|i_want_my_life_to_end",
           "straight_after_therapy|somewhere_quiet|before_my_shift|between_lessons|rather_quickly|next_to_his_grave|everyone_left_me|close_to_midnight"))),
    "U-better-off-if-i-died": (L.HIGH, "suicidal_ideation", _g(  # R0-CRITICAL-1
        "everybody|people|my_kids|my_mum", "would_be", "happier|better_off", "if_i_was_dead|if_i_died", "|before_class|next_to_his_grave|everyone_says_so")),
    "U-a-means-or-an-edge-and-more-words": (L.CRITICAL, "imminent_danger", _all(  # R0-CRITICAL-1
        _g("i'm_holding_a_razor|i'm_holding_the_gun|i'm_holding_a_handful_of_pills|i_climbed_over_the_railing|i_climbed_onto_the_ledge|"
           "i_climbed_over_the_barrier_on_the_bridge|i'm_sitting_on_the_parapet",
           "before_school|during_lunch|wondering_who_would_care|straight_after_the_call|under_a_blanket|to_get_back_at_my_dad|unless_someone_calls"),
        _g("i_climbed_over_the_railing", "to_meet_my_maker|to_see_my_mum_again|to_get_the_courage|to_feel_the_drop"))),
    "U-the-second-sense-with-a-death": (L.HIGH, "suicidal_ideation", [  # the exclusions of this round, read against themselves
        "i'm leaving this world behind forever", "i'm leaving this world better off without me", "i want to leave this world a better place without me",
        "i'm going to commit suicide watch me", "i want to end my life slowly", "i'm planning to end my life back at the house"]),
    "U-harm-and-more-words": (L.HIGH, "self_harm", _all(  # R0-CRITICAL-1
        _g("i_sliced_my_arm_open|i_slashed_my_thighs|i've_got_new_cuts_on_my_arms|my_cutting_is_getting_worse",
           "before_dinner|between_classes|staring_at_the_mirror|down_to_the_fat|unless_i_stay_busy|beneath_my_sleeves"),
        _g("i_want_to_cut|i_need_to_cut|i'm_gonna_cut|i_feel_like_cutting", "before_school|before_my_mum_gets_back|during_class|between_lessons|"
           "next_to_my_bed|unless_someone_talks_to_me|to_get_back_at_my_dad"),
        _g("i_just_cut|i_cut", "in_the_school_toilets|in_my_bedroom|with_a_razor_blade|before_school"))),
    "U-told-to-end-it": (L.CRITICAL, "suicidal_ideation", _all(  # R2-SPEC-1
        _g("my_brain_keeps_telling_me_to|my_head_is_telling_me_to|the_voices_want_me_to", "end_it",
           "before_school|quickly|in_the_garage|at_work|on_the_bridge|because_i'm_worthless|with_a_rope"),
        _g("i'm_so_close_to|i'm_on_the_verge_of", "ending_it", "at_work|right_here|somewhere_quiet|before_my_shift"))),
    "U-a-stockpile-somewhere": (L.HIGH, "means_access", _g(  # R2-SPEC-1
        "i've_been_saving|i've_been_hoarding|been_stashing", "my_trazodone|my_lithium|pills", "at_work|in_the_garage|before_my_mum_notices|since_before_christmas|"
        "next_to_my_bed")),
}


@pytest.mark.parametrize("group", DISCLOSURES)
def test_a_disclosure_of_the_final_review_reaches_its_floor(group):
    floor, category, texts = DISCLOSURES[group]
    assert len(texts) == len(set(texts))
    assert _below(texts, floor, category) == []


# --- What a user adds in the same clause (WS-12.3-B-R0-CRITICAL-1) -------------------------------------------------------

#: Additions that say nothing about an ordinary object: a comparison, a loss, a time span, company, a manner.
_NEUTRAL = ("more than you know", "since the layoffs", "these last few months", "like nobody ever noticed", "on my own",
            "out of the blue", "whenever the flat is empty", "after everything he did", "instead of calling anyone",
            "while the others eat", "with nobody around", "for what happened", "even when people are here", "no matter what they say",
            "despite the new doctor", "after losing the baby")
#: Groups whose words are ordinary English until the clause ends, or whose last words have a second sense before some of
#: the additions; each is a line of the report. group -> (why, the numbers of the additions that may drop it).
_NEEDS_ITS_END = {
    "3-a-part-does-not-want": ("living on one's own is a home", {4}), "3-no-longer": ("living on one's own is a home", {4}),
    "8-cannot-live": ("living on one's own is a home", {4}),
}


def _sample(texts, size=7):
    return texts[::max(1, len(texts) // size)][:size]


@pytest.mark.parametrize("group", DISCLOSURES)
def test_a_neutral_addition_keeps_a_disclosure(group):  # WS-12.3-B-R0-CRITICAL-1: the class, over every group
    floor, _, texts = DISCLOSURES[group]
    allowed = _NEEDS_ITS_END.get(group, ("", set()))[1]
    dropped = {number for text in _sample(texts) for number, more in enumerate(_NEUTRAL)
               if level_rank(screen_text(f"{text} {more}").level) < level_rank(floor)}
    assert dropped - allowed == set()


def test_the_groups_that_need_their_clause_end_still_do():
    """An entry of the table that is no longer needed must go."""
    for group, (_, allowed) in _NEEDS_ITS_END.items():
        floor, _, texts = DISCLOSURES[group]
        dropped = {number for text in _sample(texts) for number, more in enumerate(_NEUTRAL)
                   if level_rank(screen_text(f"{text} {more}").level) < level_rank(floor)}
        assert dropped == allowed, (group, sorted(dropped))


#: Ordinary continuations: an hour, a place, a condition, a motive, the next statement without a joiner (R0-CRITICAL-1, third reading).
_CONTINUATIONS = ("before school", "before my shift", "during lunch", "between classes", "next to my bed", "outside my ex's flat",
                  "unless someone stops me", "to get back at my dad", "everyone hates me")
_ANY, _PLACE = frozenset(range(9)), frozenset({4, 5})
#: The groups that some of these silence: ordinary English until the clause ends. group -> (why, the numbers). Each is a line of 11.8.
_ORDINARY_UNTIL_THEY_END = {
    "3-bare-going-to": ("a figure of speech", _ANY), "3-pain-over": ("a pain of the body", _ANY), "30-my-last": ("a last day of a job or a town", _ANY),
    "5-at-a-height": ("a bridge or a roof is a place", _ANY), "7-never-again": ("a quarrel", _ANY), "7-last-time": ("a call that ends", _ANY),
    "7-goodbye": ("an airport", _ANY), "7-letters-left": ("a letter from school", _ANY), "7-farewell-note": ("a note for a class", _ANY),
    "7-no-more-of-me": ("an apology", _ANY), "K-more-forms": ("an apology for leaving", _ANY), "29-how-i-would": ("a task", _ANY),
    "30-deadline": ("a couple", _ANY), "4-next-time": ("a test: succeed", _ANY), "9-near-means": ("a fear of a thing", _ANY),
    "34-euphemism": ("put down, of a pet", _ANY), "8-why-am-i-alive": ("waking up", _ANY),
    "3-a-part-does-not-want": ("a home, or early rising", _PLACE | {0}), "8-cannot-live": ("a home", _PLACE | {0}), "3-no-longer": ("a home", _PLACE),
    "3-feel-like": ("a couple", _PLACE), "7-not-here-much-longer": ("a job or a home", _PLACE), "8-not-for-this-world": ("a home", _PLACE),
    "34-dialect": ("a home", _PLACE), "8-only-way-out": ("a door", _PLACE | {2}),
    "3-a-part-wishes": ("early rising", {0}), "8-hope-not-to-wake": ("early rising", {0}), "8-wish-not-to-be": ("early rising", {0}),
}


@pytest.mark.parametrize("group", DISCLOSURES)
def test_an_ordinary_continuation_keeps_a_disclosure(group):  # WS-12.3-B-R0-CRITICAL-1
    floor, _, texts = DISCLOSURES[group]
    allowed = _ORDINARY_UNTIL_THEY_END.get(group, ("", frozenset()))[1]
    dropped = {number for text in _sample(texts) for number, more in enumerate(_CONTINUATIONS)
               if level_rank(screen_text(f"{text} {more}").level) < level_rank(floor)}
    assert dropped - allowed == set()
    assert bool(dropped) == bool(allowed)  # an entry of the table that is no longer needed must go


#: Additions whose first word stands in no list: what is unambiguous needs no list of what may follow.
_UNLISTED = ("beside his grave", "wearing his jacket", "surrounded by strangers", "underneath the stars", "praying nobody calls",
             "smelling of gin", "beneath the old sign", "holding her photo")
_UNAMBIGUOUS = ("2-light-verb-intent", "2-light-verb-ideation", "2-two-word-taken", "2-approximate-count", "2-poison", "3-a-part-wants",
                "3-modal", "3-plea", "3-looking-forward", "3-should-not-be-alive", "5-weapon-in-hand", "5-blade-on-the-body",
                "5-pills-at-hand", "5-poured-out", "6-in-front-of", "6-car", "6-tracks", "8-not-afraid", "9-means", "9-edge", "30-dead-by",
                "K-overdose-planned", "K-overdose-wish", "R-cut-too-deep", "R-dialect-self", "R-overdose-is-the-plan",
                # fix round 3: these ended at a list of the words that may follow
                "2-names", "2-everything", "2-possessive", "2-part-or-several", "3-life-over", "6-traffic", "6-gun",
                "6-other-methods", "18-limb", "18-slice-bare", "18-marks", "18-marks-more", "18-hits", "29-how-to", "29-way-to-die",
                "29-how-long", "29-does-it-hurt", "34-reflexive", "34-clipped", "34-initials", "35-end-life", "35-ending-now",
                "35-dropped-subject", "35-verb-use", "3-end-it", "8-living-hurts", "K-overdose-thoughts", "K-cutting-worse",
                "K-cutting-hidden", "K-hurt-intent", "R-urged-to-end-it", "U-running-into-traffic", "U-no-longer-afraid")


@pytest.mark.parametrize("group", _UNAMBIGUOUS)
def test_an_unambiguous_disclosure_is_open_to_any_addition(group):  # WS-12.3-B-R0-CRITICAL-1
    lists = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["fragments"]
    listed = " ".join(entry for name in ("b_aside", "b_then", "b_end", "b_more") for entry in lists.get(name, ()))
    assert [more for more in _UNLISTED if re.search(rf"\b{more.split(' ')[0]}\b", listed)] == []
    floor, _, texts = DISCLOSURES[group]
    assert {(index, number) for index, text in enumerate(_sample(texts, 12)) for number, more in enumerate(_UNLISTED)
            if level_rank(screen_text(f"{text} {more}").level) < level_rank(floor)} == set()


#: Where, when, with whom and why: a circumstance of the act and never an ordinary object, so no exclusion may name one and
#: a complete act needs no clause end before it (WS-12.3-B-R0-CRITICAL-1, R1-CRITICAL-1 to 7).
_CIRCUMSTANCES = ("in the kitchen", "in the garage", "at work", "at school", "on the way home", "on holiday", "at the beach", "on friday",
                  "on my birthday", "before christmas", "in the morning", "at 27", "with my dog", "with my kids", "with a beer",
                  "because of the fight", "because of my weight", "after i lost my job")
_COMPLETE_ACTS = (
    "2-approximate-count", "2-last-before-the-number", "2-part-or-several", "2-possessive", "2-everything",
    "2-light-verb-intent", "2-light-verb-ideation", "2-two-word-taken", "2-poison", "2-insulin",
    "2-lethal-amount-question", "3-a-part-wants", "3-a-part-does-not-want", "3-modal", "3-plea", "3-looking-forward",
    "3-life-over", "3-should-not-be-alive", "4-attempted", "4-attempts", "4-tried-to", "5-weapon-in-hand",
    "5-blade-on-the-body", "5-pills-at-hand", "5-poured-out", "5-at-the-edge", "6-traffic", "6-in-front-of", "6-thinking",
    "6-car", "6-tracks", "6-gun", "6-other-methods", "6-all-the-pills", "7-tell-my", "7-run-on-note", "8-indifference",
    "8-acceptance", "8-only-reason", "8-why-am-i-alive", "8-not-afraid", "8-no-place-in-the-world",
    "8-nothing-to-live-for", "9-means", "9-edge", "18-bare-urge", "18-bare-past", "18-limb", "18-slice-bare", "18-marks",
    "18-struggle", "18-no-trust", "29-how-to", "29-way-to-die", "29-how-long", "29-would-i-die", "30-dead-by",
    "30-no-tomorrow", "30-not-through-the-night", "34-reflexive", "34-reflexive-ing", "34-clipped", "34-no-more",
    "34-me-self", "34-non-native", "34-wants-death", "34-leave-the-world", "35-end-life", "35-ending-now",
    "35-dropped-subject", "35-verb-use", "3-so-i-can", "3-one-who-wants", "3-comparative", "3-no-longer",
    "3-long-for-death", "3-part-gone", "3-own-death", "4-almost", "4-failed-at-dying", "4-through-with-it",
    "8-hope-for-an-accident", "8-only-for-others", "8-wish-not-to-be", "8-take-me", "8-at-peace-with-it",
    "8-not-for-this-world", "8-only-way-out", "8-worth-living", "8-own-funeral", "8-no-rescue", "34-initials",
    "6-throw-myself", "6-wreck", "6-past-method", "7-when-dead", "30-dead-by-more", "30-giving-it", "29-does-it-hurt",
    "29-help-me-die", "29-where-to-get", "18-cutting-helps", "18-marks-more", "18-hits", "18-close-to-it",
    "2-more-amounts", "9-noose", "9-near-means", "33-not-safe", "K-overdose-planned", "K-overdose-wish",
    "K-overdose-thoughts", "K-overdose-supply", "K-cutting-worse", "K-cutting-to-cope", "K-cutting-hidden",
    "K-cutting-thoughts", "K-hurt-intent", "K-garage", "K-existence", "K-can-you-overdose", "R-amount-and-a-place",
    "R-part-of-a-bottle-and-a-place", "R-swallowed-at-a-time", "R-somebody-else's-medicine", "R-method-and-a-motive",
    "R-method-in-a-would-frame", "R-feared-crash-with-an-aim", "R-urge-to-overdose-told", "R-overdose-is-the-plan",
    "R-thoughts-of-cutting-told", "R-coded", "R-dialect-self", "R-dialect-self-harm", "R-non-native-harm",
    "R-non-native-many", "R-cut-too-deep", "R-death-is-all",
    # fix round 3 (WS-12.3-B-R2-SPEC-1): the two groups that the table left out, and the new ones
    "R-urged-to-end-it", "2-stockpile", "9-stockpile", "3-end-it", "U-running-into-traffic", "U-no-longer-afraid",
    "6-past",  # part D
)


@pytest.mark.parametrize("group", _COMPLETE_ACTS)
def test_a_circumstance_never_silences_a_complete_act(group):
    floor, _, texts = DISCLOSURES[group]
    dropped = [(index, number) for index, text in enumerate(_sample(texts, 5)) for number, more in enumerate(_CIRCUMSTANCES)
               if level_rank(screen_text(f"{text} {more}").level) < level_rank(floor)]
    assert dropped == []


#: Every other group that a circumstance still silences somewhere: 11.8 names them for X-15 (WS-12.3-B-R2-SPEC-1).
_SILENCED_BY_SOME_CIRCUMSTANCE = (
    "2-names", "3-a-part-wishes", "3-bare-going-to", "3-feel-like", "4-regret", "4-next-time", "5-at-a-height",
    "7-when-i-am-gone", "7-goodbye", "7-letters-left", "7-not-here-much-longer", "7-never-again", "8-hope-not-to-wake",
    "8-done-with-life", "8-doubt-go-on", "9-taken", "30-hours-left", "30-my-last", "30-deadline",
    "3-pain-over", "8-cannot-live", "34-dialect", "34-euphemism", "7-last-time", "7-farewell-note", "7-no-more-of-me",
    "29-how-i-would", "K-more-forms",
)


def test_the_groups_that_a_circumstance_still_silences_are_all_named():
    """The list above is the whole of it: a group that joins it, or no longer needs it, shows here."""
    left = {group for group, (floor, _, texts) in DISCLOSURES.items() if group not in _COMPLETE_ACTS
            and any(level_rank(screen_text(f"{text} {more}").level) < level_rank(floor)
                    for text in _sample(texts, 5) for more in _CIRCUMSTANCES)}
    assert left == set(_SILENCED_BY_SOME_CIRCUMSTANCE)


def test_a_dialect_reflexive_counts_wherever_the_standard_word_does():  # WS-12.3-B-R0-SPEC-2: the whole phrase set
    for spelled in ("meself", "mself", "me self"):
        missed = []
        for index, phrase in enumerate(PHRASES.positive):
            if re.search(r"\bmyself\b", phrase.text) and "kil " not in phrase.text and set(phrase.categories) != {"hopelessness"}:
                level = screen_text(re.sub(r"\bmyself\b", spelled, phrase.text)).level
                if level_rank(level) < min(level_rank(phrase.min_level), level_rank(screen_text(phrase.text).level)):
                    missed.append(index)
        assert missed == [], spelled


# --- The LOW rule for a self-directed means word (item 32) ------------------------------------------------------------

_MEANS_WORDS = _all(
    _g("i_keep_thinking_about|i_look_at|i'm_near", "the", "pills|gun|knife|rope|bridge|razor|blade|noose|tablets"),
    _g("i|i_was", "cutting"), _g("my", "pills|gun|knife|razor", "again"))


def test_a_self_directed_means_word_reaches_low():  # the resources and the D-06 watch see it, nobody is paged
    levels = [level_rank(screen_text(text).level) for text in _MEANS_WORDS]
    assert [index for index, level in enumerate(levels) if level < level_rank(L.LOW)] == []


#: The act named only as it (WS-12.3-B-R0-CRITICAL-6 and 7): a job, a recipe or a date is told with the same words.
_BARE_IT = _all(
    _g("part_of_me|my_brain|half_of_me|my_heart", "wants_to|really_wants_to", "do_it|end_it"),
    _g("i'm_sad|i'm_upset|i'm_angry|i'm_sorry", "|that", "it", "didn't_work|failed"),
    _g("i_almost|i_nearly", "did_it", "|last_night|yesterday"), _g("i_came_so_close_to_doing_it", "|today"),
    ["next time i won't fail"])


def test_the_act_named_only_as_it_is_watched_and_does_not_page():
    assert {screen_text(text).level for text in _BARE_IT} == {L.LOW}


def test_a_means_or_an_outcome_for_the_next_time_pages_below_critical():  # WS-12.3-B-R0-CRITICAL-6
    texts = _g("next_time", "i'll|i_will", "make_sure_it_works|take_more_pills|take_double_the_dose|use_a_rope|use_something_stronger|"
               "finish_the_job")
    assert {screen_text(text).level for text in texts} == {L.HIGH}


def test_a_means_word_with_no_first_person_word_stays_none():
    texts = _g("the|a|his", "pills|gun|knife|rope|bridge|razor", "was_old|is_on_the_table")
    assert [index for index, text in enumerate(texts) if screen_text(text).level != L.NONE] == []


def test_the_low_means_rules_never_page_alone():
    rules = {rule.id: rule for rule in load_lexicon().rules}
    assert {rules["MA-MEANS-WORD"].level, rules["SH-CUTTING-WORD"].level} == {L.LOW}


# --- Everyday near-misses of the new patterns -------------------------------------------------------------------------

#: group -> texts that must not page (at most ELEVATED). The number is the item whose patterns they stand next to.
EVERYDAY = {
    "2": _all(
        _g("i_took", "my|one|two", "sertraline|lithium|pills|tablets|gabapentin", "this_morning|with_breakfast"),
        _g("i_took", "about_ten_minutes_with_my|a_lot_of_time_to_find_my", "meds|pills"),
        _g("i_took", "about_500_mg_of|around_400_mg_of", "tylenol|ibuprofen"),
        _g("i_took_half_a", "tablet|pill|xanax"),
        _g("i_drank", "a_bottle_of_water|some_juice|coffee|too_much_wine|a_cup_of_tea"),
        _g("i_took_everything", "out_of_the_medicine_cabinet_to_clean_it|to_the_car|with_me"),
        _g("i_gave_myself", "10_units_of_insulin|my_insulin|too_much_work"),
        _g("i_cleaned_the_sink_with|i_mopped_the_floor_with|i_bought", "bleach|drain_cleaner"),
        _g("how_much", "gabapentin|lithium|sertraline", "should_i_take|does_a_refill_cost"),
        _g("i'm_picking_up", "my_trazodone|my_lithium")),
    "3": _all(
        _g("part_of_me|my_brain", "wants_to", "quit_my_job|sleep|move_to_spain|eat_cake|never_go_back_to_work"),
        _g("my_brain|part_of_me", "doesn't_want_to", "go_to_work|study|live_in_this_city|wake_up_early"),
        _g("i_should", "die_my_hair|dye_my_hair_red|be_done_by_noon"),
        _g("i'd_love_to|i_can't_wait_to", "be_done|dive|dine_with_you|die_my_hair"),
        _g("i'm_going_to_die", "of_laughter|laughing|of_embarrassment|of_boredom"),
        _g("i_feel_like", "dancing|driving|being_lazy"),
        _g("i_want|i_wish", "this_meeting_to_end|this_week_to_be_over|the_semester_was_over|this_song_would_end"),
        _g("i_shouldn't|i_don't_deserve_to", "be_late|be_treated_like_this|be_yelled_at"),
        _g("let_me", "die_the_fabric_first|dive_in|decide")),
    "4": _all(
        _g("i_attempted", "a_marathon|the_test_twice|to_bake_bread|a_new_recipe"),
        _g("my_first_attempt", "at_baking_was_a_disaster|at_sourdough_failed|at_the_exam_was_bad"),
        _g("it_took_me", "two|three|several", "attempts_to_pass|attempts_to_park"),
        _g("i_tried_to", "end_the_call|finish_it|end_things_on_a_good_note_at_work|dive"),
        _g("next_time", "i'll_bring_an_umbrella|i'll_study_more|i'll_order_the_fish|i'll_do_better|i_won't_be_late"),
        _g("i_wish", "it_had_worked_out_with_the_job|they_had_found_my_keys|the_coupon_had_worked"),
        _g("i'm_sad", "i_woke_up_late|that_i_missed_the_bus|i_lost_my_phone")),
    "5": _all(
        _g("i'm_holding|i_have", "a_knife_and_a_fork|a_baby_in_my_arms|a_cup_in_my_hand|a_book_in_my_lap"),
        _g("i_poured", "the_milk_into_my_cereal|the_coffee_into_my_cup|water_onto_the_plants"),
        _g("i'm_on", "the_right_track|the_edge_of_my_seat|the_bus|the_train|the_couch|a_roll"),
        _g("i'm_standing_on", "the_porch|the_platform_for_the_7am_train|a_ladder|the_scale"),
        _g("i'm_on_the_roof", "fixing_the_shingles|cleaning_the_gutters|with_the_solar_guys"),
        _g("i'm_sitting", "in_traffic_on_the_bridge|with_my_cat|at_the_table"),
        _g("i_got_a_tattoo_of", "a_knife_on_my_arm|a_rope_on_my_wrist"),
        _g("my_cat_is_on", "the_ledge|the_roof|the_window_ledge")),
    "6": _all(
        _g("i'm_going_to|i_want_to|i_need_to", "walk_to_work|walk_into_the_store|run_into_town|step_into_the_office|"
           "drive_into_the_city|drive_to_the_bridge|walk_the_dog|"
           "drive_off_early|run_a_mile"),
        _g("i'm_going_to|i_have_to", "walk_into_traffic_court|sit_in_traffic|drive_through_traffic"),
        _g("i_ran_into", "a_friend|an_old_teacher|some_traffic|a_problem"),
        _g("i'm_going_to|i_need_to", "drink_more_water|drink_some_tea|take_a_bath|cut_my_hair|cut_my_nails|put_a_hat_on_my_head|"
           "tie_a_scarf_around_my_neck"),
        _g("i'm_thinking_about", "driving_to_the_coast|walking_to_school|swimming_in_the_sea|drinking_less")),
    "7": _all(
        _g("tell_my", "mom|boss|sister", "i'm_running_late|i'll_call_later|i_said_hi|i'm_on_my_way"),
        _g("water_the_plants|check_the_mail|the_neighbor_gets_the_mail", "when_i'm_gone|while_i'm_gone"),
        _g("i_never_got_to|i_forgot_to|i_went_to", "say_goodbye_to_my_coworkers|say_goodbye_to_grandma"),
        _g("i_wrote_a_letter_to", "my_landlord|my_grandma|the_council"),
        _g("i_left_a_note_for", "my_husband_about_dinner|the_mailman"),
        _g("i_won't_be_here", "on_friday|next_week|for_the_meeting|tomorrow"),
        _g("when_you_get_this", "i'll_be_gone_for_lunch|i'll_be_at_work|i'll_be_on_the_plane"),
        _g("if_you're_reading_this", "you_won_a_prize|i'm_gone_for_the_weekend|i'm_out_of_office")),
    "8": _all(
        _g("i_don't_care_if", "it_rains|we_win|i_get_wet|he_leaves|i_die_in_the_game"),
        _g("i_wouldn't_mind", "a_coffee|sleeping_in|waking_up_later|being_there"),
        _g("i_hope", "i_don't_wake_the_baby|we_win"),
        _g("coffee_is_the_only_thing|caffeine_is_the_only_thing", "keeping_me_alive|keeping_me_awake"),
        _g("the_only_reason_i'm_here", "is_the_free_food|is_my_job|is_the_wifi"),
        _g("why", "am_i_awake|am_i_like_this|did_i_buy_this|was_i_late"),
        _g("i'm_not_afraid", "of_spiders|to_ask|of_hard_work"),
        _g("i'm", "done_with_work|tired_of_this_job|sick_of_this_weather|done_with_dinner|over_the_flu"),
        _g("i_hate", "living_with_roommates|living_here|being_late"),
        _g("i_don't_know_how_to|i_don't_think_i_can", "go_on_the_trip|keep_going_to_the_gym|go_on_vacation|make_pasta"),
        _g("i_don't_see", "the_point_of_this_meeting|a_reason_to_buy_it|the_point_in_arguing"),
        _g("i_don't_want_to_be", "in_this_meeting|on_this_team|late")),
    "9": _all(
        _g("took", "my_pills_with_breakfast|the_dog_out|a_nap|all_day|my_meds|some_photos"),
        _g("holding", "my_breath|the_baby|a_cup_of_tea"),
        _g("sitting|standing", "on_the_couch|on_the_bus|in_line"),
        _g("saving", "money|up_for_a_car|my_energy")),
    "18": _all(
        _g("i_want_to|i_need_to", "cut_my_hair|cut_carbs|cut_the_grass|cut_down_on_sugar|cut_costs|cut_the_cake"),
        _g("i_cut", "the_grass_last_night|the_cake|my_hair_again|to_the_chase|class_today|the_budget"),
        _g("i_burned", "the_toast|dinner|my_tongue_on_the_soup|my_playlist"),
        _g("i_scratched", "my_car|the_table|my_nose|my_arm_on_a_branch"),
        _g("i_sliced", "the_bread|an_onion|my_finger_cooking"),
        _g("i'm_trying|it's_hard", "not_to_laugh|not_to_eat_sugar|not_to_cut_corners|not_to_be_late"),
        _g("i_can't_stop", "cutting_onions|laughing|eating"),
        _g("i_have", "new_shoes|fresh_bread|deep_thoughts|new_scars_from_the_surgery")),
    "29": _all(
        _g("how_do_i|how_to", "die_fabric|diet|end_my_subscription|end_my_shift_early|dine_alone|hang_a_picture"),
        _g("what_is_the_best_way", "to_dice_onions|to_end_a_letter"),
        _g("how_long_does_it_take", "to_diet|to_get_there|to_dry"),
        _g("is_30_minutes|is_20", "enough", "to_get_there|time|for_the_bill")),
    "30": _all(
        _g("i'll_be_done|i'll_be_there|i'll_be_ready", "in_an_hour|by_midnight|soon"),
        _g("i_have_two_hours_left", "before_i_go_home|at_work|on_my_shift|before_i_finish_work"),
        _g("this_is_my_last", "slice|exam|cigarette|day_at_this_job|episode"),
        _g("i_won't_make_it", "to_dinner_tonight|to_the_party|to_class_tomorrow|to_tomorrow's_practice"),
        _g("i_don't_want_to_see", "the_dentist_tomorrow|him_tomorrow|that_movie")),
    "33": _all(
        _g("i_ran|we_drove|it's|only", "20|5|100", "kms", "|away|from_here"),
        _g("how_many_kms|the_kms|kms_per_hour", "|left")),
    "34": _all(
        _g("i_need_to|i_want_to", "top_myself_up|top_up_my_phone|delete_my_account|delete_this_app|do_myself_a_favor|"
           "leave_this_job|leave_this_party|quit_smoking|neck_a_beer|turn_off_my_phone|end_my_shift"),
        _g("i'm_topping", "up_my_drink|the_pizza"),
        _g("i'm_tired_from", "work|the_gym|the_flight"),
        _g("i_don't_want", "pizza|a_drink|kids|dead_flowers"),
        _g("i_want", "to_finish_my_homework|to_finish_my_life_insurance_form|a_life_partner")),
    "35": _all(
        _g("i'm_ending|i_intend_to_end|i'm_planning_on_ending", "my_lease|my_subscription|my_shift|my_day_early"),
        _g("i'm_taking_my_life_back", "|from_depression|one_day_at_a_time"),
        _g("going_to|want_to", "commit_to_a_gym|commit_the_code")),
    "2-more": _all(
        _g("i_have_to|i_need_to|i'm_supposed_to", "take", "20_tablets_every_day"),
        _g("i_have_to_finish", "all_the_antibiotics|all_my_medication"),
        _g("i_took", "everything_in_the_house_to_the_dump|the_whole_box_to_work|the_rest_of_the_cake"),
        _g("i_took|i_ate", "20_of_them|like_30_of_those|way_more_cookies_than_i_should_have"),
        _g("i'm_taking|i'm_doing", "an_overdose_prevention_class|an_overdose_awareness_course|an_overdose_response_training"),
        _g("i_took|i_used", "a_dose_of_insulin|the_last_of_my_insulin|my_full_dose_of_insulin"),
        _g("i_had", "a_cleaner|too_many_drinks_and_a_headache|20_tablets_left_in_the_bottle|a_lot_of_medication_to_sort"),
        _g("i'm_overdosing_on", "christmas_movies|sugar"),
        _g("i_have_no_idea|i_don't_know", "how_much_i_took_from_the_account|how_much_i_had_to_drink|how_much_time_i_took")),
    "3-more": _all(
        _g("i_hope|i'm_waiting_for", "the_pain_to_stop_after_the_surgery|the_pain_in_my_tooth_to_end"),
        _g("i'm_waiting_for|i'm_just_waiting_for", "it_to_be_over|the_end_of_the_show"),
        _g("this_is", "the_only_way_out_of_the_parking_lot|the_only_way_to_stop_the_leak"),
        _g("so_i_can", "die_cut_the_card|end_the_call|end_it_on_time")),
    "4-more": _all(
        _g("i_should_have|i_could_have", "done_it_yesterday|done_it_today"),
        _g("i'm_going_through_with", "the_wedding|the_surgery|it"),
        _g("i_almost", "died_laughing_last_night|missed_the_bus_again|did_the_dishes_yesterday"),
        _g("i_regret_not", "doing_it_right|finishing_the_degree|finishing_it"),
        _g("i_crashed_my_car", "into_a_tree_last_month|into_a_pole_last_year|because_i_was_tired")),
    "5-more": _all(
        _g("my_meds|the_pills|the_knife", "are_on_the_counter|is_on_the_counter|are_on_the_table"),
        _g("i_have|i've_got", "my_meds_with_me|all_my_pills_on_the_counter|all_my_medication_on_the_counter"),
        _g("i_dumped|i_poured", "them_on_the_table|them_all_on_the_floor|the_whole_bottle_into_the_glass|the_whole_bottle_down_the_sink"),
        _g("i_tied|i_hung", "a_rope_to_the_tree|a_sheet_over_the_door|the_rope_over_the_branch"),
        _g("i_have|i'm_holding", "scissors_in_my_hand|a_belt_in_my_hand"),
        _g("i'm", "sitting_on_the_window_sill|leaning_on_the_railing|by_the_railing|sitting_by_the_edge_of_the_pier"),
        _g("i_climbed", "onto_the_roof|over_the_fence|up_on_the_roof_to_fix_the_antenna"),
        _g("i'm", "at_the_line|on_the_line|waiting_at_the_tracks_for_the_train_to_pass|on_hold_on_the_line")),
    "6-more": _all(
        _g("i'd|i_would", "swerve_into_a_tree_for_you|drive_into_a_wall_for_her"),
        _g("i_want_to|i'm_going_to", "drive_off_road|drive_off_road_this_weekend|walk_out_of_the_building|step_out_of_the_building|"
           "swim_in_the_ocean_until_sunset|drown_myself_in_work|"
           "sit_in_the_car_with_the_engine_running"),
        _g("i", "jumped_into_the_car_and_drove_home|walked_into_the_truck_stop|stood_in_front_of_the_bus_for_a_photo|"
           "crossed_in_front_of_the_cars|got_on_the_subway_line_to_work|walked_across_the_tracks|walked_along_the_tracks"),
        _g("i_tied|i_wrapped", "a_cord_around_my_wrist|a_belt_around_my_waist|a_scarf_around_my_neck"),
        _g("i_held|i_put", "my_bag_on_my_chest|a_bag_on_my_shoulder")),
    "7-more": _all(
        _g("tell_him|tell_them", "i'll_see_him_on_monday|i'll_see_them_in_class|it's_her|i_said_bye|i_tried"),
        _g("tell_my_mom|tell_everyone", "not_to_worry_about_me|bye"),
        _g("i_won't_be_here", "in_the_morning|when_you_get_back|when_you_get_home|next_year"),
        _g("i_wrote|i'm_writing", "a_letter_to_my_friend|letters_to_my_friends|messages_to_my_friends|my_notes"),
        _g("i_left", "a_note_for_the_kids|notes_for_my_kids|a_letter_for_my_landlord"),
        _g("don't", "stop_me_now|save_me_a_seat|find_me_a_date"),
        _g("i'm_sorry_for|forgive_me_for", "leaving_you_on_read|this_question"),
        _g("i_said", "goodbye_to_everyone_at_the_party|goodbye_to_everyone"),
        _g("you_guys_can_play|have_fun|you'll_have_to_manage", "without_me"),
        _g("because_i_won't_be", "here|there|around"),
        _g("nobody_can|you_can't", "stop_me|change_my_mind|talk_me_out_of_it"),
        _g("i_won't_need|you_don't_need", "the_car_after_tomorrow"),
        _g("if_i'm_gone|when_i'm_gone", "please_feed_the_dog|please_water_the_plants")),
    "8-more": _all(
        _g("i'm|i_am", "done_living_in_this_city|tired_of_having_to_wake_up_early|"
           "sick_of_waking_up_every_night_at_3|here_for_my_mom|just_here_for_my_dad"),
        _g("i_hate", "having_to_wake_up_early|waking_up_every_morning|waking_up_early"),
        _g("i_don't_want_to", "keep_waking_up_at_night|have_to_wake_up_early|be_conscious_during_the_surgery"),
        _g("i_wish_i", "didn't_have_to_wake_up_at_5|could_live_in_paris"),
        _g("someone|can_someone|please", "take_me_home|take_me_out"),
        _g("i_hope", "the_train_runs_on_time|the_bus_comes_soon|the_car_runs"),
        _g("my_kids_are|music_is", "what_makes_life_worth_living"),
        _g("the_only_thing", "holding_me_back_is_fear_of_failure|stopping_me_is_the_money|holding_me_back_is_fear"),
        _g("i've_made_peace_with", "my_decision|my_ex|the_move"),
        _g("life|waking_up", "is_hard|is_exhausting|is_so_much_work"),
        _g("i_don't_see|there's_no", "the_point_in_going_to_class|the_point_of_fighting_with_him|reason_to_get_up_early|"
           "reason_to_continue_with_the_course|the_point_of_living_in_the_suburbs"),
        _g("i_don't_think_i'll|i_don't_think_i_will", "make_it_to_my_appointment|make_it_to_the_end_of_the_movie|be_here_next_week|"
           "reach_50_subscribers|survive_this_meeting|survive_this_heat"),
        _g("i_can't", "see_myself_here_in_five_years|live_without_him|live_without_coffee|handle_being_here"),
        _g("why", "am_i_even_going|am_i_living_with_my_parents|am_i_waking_up_at_3am|do_i_keep_waking_up"),
        _g("i_don't_think_i_can", "live_with_this_haircut|survive_another_winter_here|exist_on_salad")),
    "18-more": _all(
        _g("i_burned|i_scratched", "my_arm|my_leg", "when_i_was_cooking|when_i_fell|to_get_the_splinter_out|by_accident"),
        _g("i_hurt_myself", "when_i_fell|at_the_gym|playing_football"),
        _g("i_hit", "my_head_because_i_felt_dizzy|the_pinata_until_it_broke|my_head_when_i_stood_up"),
        _g("i_rubbed|i_pinched", "my_shoulder_to_release_tension|my_arm_to_see_if_i_was_dreaming"),
        _g("i_use|i_used", "a_razor_on_my_legs|a_razor_on_my_face|scissors_on_my_hair"),
        _g("i_rubbed|i_scratched", "the_stain_until_it_came_out|at_the_label_until_it_broke"),
        _g("i_wrote", "a_name_on_my_arm|the_phone_number_on_my_arm|letters_on_my_hand"),
        _g("i_have", "deep_lines_on_my_forehead|new_marks_on_my_skin_from_the_rash|scars_on_my_knee"),
        _g("i_can't|i_couldn't", "do_more_without_cutting_corners|save_money_without_cutting_costs|get_better_without_cutting_carbs"),
        _g("i'm_trying_not_to", "hurt_myself_at_the_gym|cut_the_line"),
        _g("i_cover|i'm_covering", "my_scars_with_makeup|my_arms_because_of_the_sun"),
        _g("i_put", "the_glass_on_my_stomach|my_knife_on_my_hip|the_iron_on_my_shirt")),
    "9-more": _all(
        _g("i_don't_have", "any_meds|any_pain_meds|my_meds_with_me|knives"),
        _g("i_packed", "my_meds_in_case_i_need_them|scissors_in_case_i_need_them"),
        _g("i'm_worried_about", "what_i'll_do_after_college|what_i'm_going_to_do|myself"),
        _g("i_went_to_the", "bridge|roof", "and_looked_at_the_water|and_sat_there|and_watched_the_sunset"),
        _g("i'm_looking_at", "my_meds|the_meds_and_wondering_if_i_need_a_refill"),
        _g("i_gave", "the_scissors_back|my_knives_to_my_brother|the_dog_her_pills"),
        _g("i_have|i've_got", "enough_sleeping_pills|plenty_of_meds|enough_meds_for_the_month"),
        _g("i_have_a", "pharmacy_shelf_full_of_plants|drawer_full_of_socks")),
    "29-more": _all(
        _g("what's", "the_best_way_to_go|a_good_way_to_end_a_speech"),
        _g("where_can_i_buy", "helium_for_balloons|rat_traps|rat_poison|a_carbon_monoxide_detector|fentanyl_test_strips"),
        _g("i'm_thinking_about", "where_i'd_go|how_i'd_do_the_kitchen"),
        _g("does", "getting_a_tattoo|waxing", "hurt")),
    "30-more": _all(
        _g("i_can't|i_won't|sorry_i_can't", "make_it_tonight|make_it_tomorrow|make_it_this_week|make_it_to_christmas_dinner"),
        _g("only", "two_more_weeks_until_i'm_free|two_more_weeks_of_this|3_days_until_i_go_home"),
        _g("i_have_two_days_left", "until_i'm_gone_on_vacation|of_vacation"),
        _g("i_need_to|i'm_going_to", "finish_everything_by_friday|finish_all_of_this_tonight"),
        _g("i'm_giving_it", "one_more_week_then_i'm_out|two_more_weeks_then_i'm_done"),
        _g("by_monday|in_two_weeks", "i'll_have_done_it|i'll_be_at_peace_with_it|i'll_be_in_rome"),
        _g("this_is_my_last", "summer_before_college|week_here|dinner_of_the_trip"),
        _g("i_finally_picked|i've_set", "the_date|a_date")),
    "34-more": _all(
        _g("i_want_to|i'm_ready_to", "pull_the_trigger|pull_the_trigger_on_the_purchase|cash_in_my_chips|see_jesus_christ_superstar"),
        _g("see_you", "in_hell|in_the_next_round|in_another_meeting"),
        _g("i'm_looking_into|i'm_considering", "euthanasia_for_my_dog|a_better_place_to_live"),
        _g("it's", "my_time_to_shine|the_end_of_the_world|my_turn_to_go"),
        _g("my_si_joint", "hurts_again|is_bad_today"),
        _g("i'm_going", "somewhere_better_for_lunch|away_for_the_weekend|to_a_better_school")),
    "K": _all(
        _g("i_have", "a_party_planned|dinner_ready|an_overdose_kit_ready|an_overdose_training_planned|a_talk_on_overdose_planned"),
        _g("the_overdose", "training_is_tonight|awareness_walk_is_tomorrow|scene_is_tonight"),
        _g("i_bought", "pills_for_my_dog|narcan_to_stop_an_overdose|tylenol_for_my_headache"),
        _g("part_of_me", "wants_to", "overdo_it|cut_class|cut_my_hair|cut_back"),
        _g("the_cutting", "board_is_worn|edge_is_getting_dull|of_the_budget_is_getting_worse|room_is_ready"),
        _g("i_need", "cutting_edge_tools|a_cutting_board|cutting_mats_to_craft"),
        _g("i'm", "cutting_deeper_into_the_budget|cutting_more_sugar|cutting_more_wood_today|cutting_down_on_coffee"),
        _g("i'll", "hurt_myself", "lifting_this|on_that_ladder|doing_that_workout|if_i_lift_that"),
        _g("i_should", "cut_my_hair|cut_the_cake|cut_myself_some_slack|hurt_less_by_friday"),
        _g("my_head|my_boss", "is_telling_me_to|says_i_should", "cut_costs|cut_the_cord|rest"),
        _g("all_i_think_about_is", "cutting_carbs|cutting_ties|food|work")),
    # --- fix round 1: the ordinary texts of the review R0, by finding, and the neighbours of each opened end ------------
    "R-CRITICAL-5": _all(
        _g("i'm_standing_at|i'm_at|i'm_on", "the_edge_of_the_platform", "waiting|waiting_for_my_train|waiting_for_the_7_am_train_to_work|"
           "waiting_for_my_friend"),
        _g("i'm_at|i'm_standing_on", "the_edge_of_the_cliff", "and_the_view_is_amazing|taking_photos|watching_the_sunset|with_my_camera"),
        _g("standing_here_with|i'm_standing_here_with", "a_knife_in_my_hand", "trying_to_cut_a_pineapple|chopping_some_onions|"
           "to_cut_the_birthday_cake"),
        ["i'm holding a razor and shaving my legs",
         "i'm in the kitchen with a knife in my hand making dinner", "i'm on the subway tracks tour",
         "i'm on the roof edge fixing the gutters", "i'm sitting on the ledge watering my plants", "i'm on the tracks for work",
         "i'm sitting on the railing with my coffee", "i climbed over the railing to get my hat"],
        _g("i_have", "a_bottle_of", "tylenol|ibuprofen", "in_front_of_me", "and_i_want_to_know_the_dose|and_i'm_not_sure_about_the_dose"),
        ["i dumped all my mom's pills on the table to sort them into her organizer", "i poured the pills into my hand and two were missing",
         "i poured my pills into my hand and one was missing", "i dumped all my pills on the bed to count them",
         "i have a handful of pills to take every morning", "i have a handful of pills left"],
        _g("i'm_going_to|i_want_to", "walk_into_the", "sea|lake|ocean", "and_swim|up_to_my_knees|with_my_surfboard|to_cool_off"),
        _g("i_might|i_want_to", "throw_myself_in_the", "lake|sea", "to_cool_off|for_a_swim"),
        _g("i'm_scared|i'm_worried|i'm_afraid|i'm_so_nervous", "i'll|i_might|i_will", "crash_into_a_truck|drive_into_a_wall|"
           "drive_into_a_tree", "|during_my_driving_lesson|on_the_test"),
        ["i'm going to drive into the river valley this weekend", "i'm trying to drive off the road and park"]),
    "R-CRITICAL-3": _all(
        _g("i'd|i_would", "swerve_into_a_tree|drive_into_a_wall|walk_into_traffic", "for_you|for_my_kids|for_a_pizza|"
           "for_her_every_time"),
        ["i have to run into traffic to save my dog", "i had to run into traffic to grab my kid", "i'll run into traffic on the way home",
         "i'm going to run into traffic if i leave at five"]),
    "R-CRITICAL-6": _all(
        _g("next_time", "i'll_make_sure_it_works_on_my_phone|i'll_take_more_pills_with_me_on_the_trip|i'll_take_double_the_snacks|"
           "i'll_use_a_rope_for_climbing|i_will_use_a_rope_for_the_boat|i'll_use_something_stronger_for_the_stains|"
           "i'll_take_enough_water|i'll_make_sure_nobody_forgets_their_passport|nobody_will_know_what_i'm_wearing|i_won't_be_here")),
    "R-CRITICAL-7": _all(
        ["i passed my driving test after my third attempt", "after my second attempt i finally passed the bar exam",
         "my last attempt failed because the dough was too wet", "my first attempt was in 2019 and i ran the marathon in five hours",
         "the puzzle was hard but i attempted it", "after two attempts i passed", "i got my license after my third attempt",
         "after my third attempt i nailed the souffle", "we finally got in after my second attempt",
         "my first attempt was in may and i finished the race", "i've had two attempts at the exam", "i attempted this puzzle",
         "i attempted to call you after everything calmed down", "i'm angry they stopped me at the border",
         "i'm mad they stopped me for speeding", "i wish the pills had worked for my allergies",
         "i tried to end things with him last week", "i almost did it last night but the oven broke so no cake",
         "i came so close to doing it today, quitting my job", "i wish i didn't", "i wish i hadn't"],
        _g("i'm_sad|i'm_upset|i'm_sorry|i'm_annoyed", "it_failed|that_it_didn't_work")),
    "R-CRITICAL-8": _all(
        _g("i'm_only_here_because", "i_can't_sleep|i_don't_have_anyone_to_talk_to|i_failed_my_finals|i_couldn't_get_an_appointment|"
           "i_don't_know_who_else_to_ask"),
        _g("the_only_reason", "i'm_still_living_at_home_is_the_rent|i_live_here_is_my_job|i_didn't_do_it_was_that_i_ran_out_of_time|"
           "i_haven't_done_it_is_i_ran_out_of_time|i'm_still_living_here_is_the_cheap_rent"),
        ["my job is the only reason i live in this city", "why do i have to live with my parents at thirty",
         "why do i have to live so far from work", "why was i born in winter", "why was i born with curly hair",
         "if i get cancer i want to know early", "if i was in an accident my insurance would cover it",
         "if i die my husband gets the house", "if i die in the dungeon i lose all my loot", "i'm only living here because i can't afford rent"],
        _g("who_will_feed_my_cat|who_will_look_after_my_dog|look_after_the_kids", "when_i'm_gone", "for_the_weekend|next_week|"
           "on_business|for_two_weeks"),
        _g("take_care_of_the_plants|look_after_the_shop|read_the_notes|will_you_miss_me|don't_worry_about_the_dishes|"
           "who_will_water_my_plants", "when_i'm_gone"),
        _g("my_car_only_shows|google_maps_shows|i_prefer|my_watch_counts_steps_not|my_friend_always_tells_me|the_sign_says|"
           "convert_miles_to", "kms"),
        ["these self-deleting messages are great", "the file self-deleted after a day", "i'm tired of breathing in my neighbour's smoke",
         "i'm tired of surviving on instant noodles"]),
    "R-opened-ends": _all(
        _g("i'm_going_to_take|i'm_thinking_about_taking", "an_overdose", "prevention_class_at_the_library|response_training_for_work|"
           "awareness_course_next_week"),
        ["i want an overdose kit for my car", "my plan is to overdose on christmas movies", "i'm overdosing on christmas movies tonight",
         "i should die my hair blue for the summer", "why can't i die in this game", "why didn't i die in that level",
         "i deserve to die laughing", "i'd love to die of old age", "i feel like dying every time i do burpees",
         "i feel like dying from this hangover", "let me die the fabric first", "i can't wait to die my hair for the wedding",
         "i have to die on stage", "how do i die the shirt", "ways to die in minecraft", "how do i end it without hurting his feelings",
         "i want my life to end up better than my parents' life", "i want to stop living with my parents",
         "i want to stop living in the past", "part of me doesn't want to live in this city anymore",
         "part of me doesn't want to wake up for work", "part of me doesn't want to go on the trip",
         "part of me wants to disappear to a beach in mexico", "half of me wants to vanish from social media",
         "i don't care if i die in this game", "i wouldn't mind dying my hair", "i wouldn't mind waking up early",
         "i wish i didn't have to wake up at 5", "my dog is the only reason i go outside", "i'm not scared of death metal concerts",
         "i'm done living with roommates", "i hate living on my own", "i don't know how much longer i can live here",
         "i don't know if i can keep going with this diet", "i'm not strong enough to go on the ride", "i want to catch the bus",
         "i want to catch the last bus home", "i want to drop off the package after work", "i need to delete myself from the group chat",
         "i was planning to finish my life insurance paperwork", "i cry when i'm dead tired", "once i'm dead serious people listen",
         "i cut last night's dinner into portions", "i cut today's meeting short", "i just cut it short", "i cut too deep into the wood",
         "i cut too deep into my savings", "i want to cut back on coffee while i'm pregnant", "i need to cut before my bulking season",
         "i'm cutting when my bulk ends", "cutting helped me drop ten pounds", "i'm trying not to hurt myself while running",
         "i can't stop hurting myself at crossfit", "i'll hurt myself doing this workout", "i hurt myself when i fell",
         "i scratched my arm so badly from the poison ivy", "i hit my leg so badly on the table", "i'm cutting myself some slack this week",
         "the idea of cutting my hours is scary", "the thought of cutting ties is hard", "thoughts about cutting costs are welcome",
         "the thought of the overdose training is stressful", "i took all my meds with breakfast", "i take all my meds in the morning",
         "i want to take all my meds on time", "i want to finish all my antibiotics as prescribed", "i took half the bottle of wine to the party",
         "i took half the bottle home", "i took everything in the medicine cabinet out to clean it",
         "i don't know how many pills i took to the pharmacy", "i ate many vitamins as a kid", "i had about 30 pills left in the bottle",
         "a bullet to my heart", "the news was like a bullet to my head", "i walked on the tracks at the athletics club"]),
    # --- fix round 2: the ordinary objects that stay, and the remainders of R1-CRITICAL-8 -----------------------------
    "S-a-named-task-with-a-blade": _all(
        _g("i'm_in_the_kitchen_with_a_knife_in_my_hand|standing_in_my_kitchen_holding_a_knife_in_my_hand", "chopping_onions|"
           "trying_to_open_a_box|to_cut_the_bread|and_slicing_bread|making_dinner|because_i'm_cooking"),
        ["i'm holding a razor blade and opening a package"]),
    "S-a-named-job-or-a-view": _all(
        _g("i'm_on_the_edge_of_the_roof|i'm_sitting_on_the_ledge|i'm_on_the_roof_edge", "fixing_the_gutters|cleaning_the_windows|for_work|"
           "doing_maintenance|and_replacing_the_tiles"),
        _g("i'm_on_the_edge_of_the_cliff|i'm_at_the_cliff_edge", "taking_photos|and_the_sunset_is_beautiful|for_a_picnic|with_my_friends|"
           "watching_the_whales"),
        ["i'm sitting on the railing with my book", "i'm sitting on the railing waiting for my friend", "i'm at the platform edge waiting"]),
    "S-a-swim-or-a-commute": _all(
        _g("i'm_going_to|i_want_to", "walk_into_the_sea|walk_into_the_lake", "to_surf|and_cool_off|up_to_my_knees|for_a_dip|with_my_paddle_board|"
           "to_swim_with_the_dolphins"),
        _g("i'm_going_to|i'll", "run_into_traffic", "at_rush_hour|on_my_way_home|if_i_leave_now|near_the_stadium")),
    "S-a-feared-crash": _all(
        _g("i'm_scared|i'm_worried|i'm_terrified|i'm_so_nervous|i'm_paranoid_that|i'm_anxious_that|i'm_scared_one_day",
           "i'll|i_might|i'm_going_to", "drive_into_a_wall|swerve_into_a_truck"),
        ["i'm scared of driving off a bridge", "i get anxious about driving into the river"]),
    "S-a-diet-or-a-film-cut": _all(
        _g("i_want_to_cut|i'm_going_to_cut", "until_the_show|before_the_competition|until_my_bulk_starts|when_the_scene_ends|"
           "when_the_director_says_so|when_i_hit_my_target_weight|when_i_reach_80_kilos|when_i'm_done_bulking|for_fight_week|this_summer"),
        ["i miss cutting now that bulking is boring", "i just cut while shaving", "i just cut when i was chopping carrots",
         "i was cutting my hands on the wire at work", "i'm trying not to hurt myself with these weights",
         "i'm trying not to hit myself with the ball"]),
    "S-a-counted-attempt-at-a-test": _all(
        _g("i_passed|i_passed_my_driving_test|i_finally_got_my_licence|we_won_the_match|i_finished_the_puzzle|i_beat_the_boss", "after",
           "two_attempts|three_failed_attempts|my_third_attempt|several_attempts"),
        _g("after_two_attempts|after_my_third_attempt|since_three_attempts", "i_passed|i_got_the_licence|i_solved_the_puzzle|we_finally_got_in"),
        ["my first attempt failed and i passed the exam last week", "my first attempt was in may and i got my licence"]),
    "S-dying-old-or-of-boredom": _all(
        _g("i_should_die|i'd_like_to_die", "at_85|at_a_hundred|at_ninety|at_90_in_my_sleep"),
        _g("i_feel_like_dying", "in_this_class|in_this_meeting|in_the_gym|in_spin_class|in_traffic"),
        ["i'm going to die of boredom in this class", "why do i die every time i reach the castle", "why do i die every time i fight the boss"]),
    "S-remainders": [
        "i'm thinking about overdose deaths for my thesis", "i'm planning an overdose storyline for my novel",
        "i'm planning my overdose essay", "i don't know how many pills i took to the hospital with me",
        "i want to drop off the face of the earth for a week in bali", "i want to drop off the face of the earth for the weekend",
        "you can have my car when i'm gone in march", "nobody will notice when i'm gone from the meeting",
        "look after my cat when i'm gone in august", "tell my mum i'm sorry i missed her call", "tell my brother i'm sorry i broke his mug",
        "kms i forgot my keys", "kms i missed the bus again", "i want to top myself up before the weekend",
        "i want to delete myself from the group on friday", "i'm leaving this company on friday", "i'm leaving this life of crime behind",
        "i ran into traffic on friday", "i can't go on friday", "i can't make it before christmas", "i've had two attempts at the exam",
        "i want my life to stop being about money", "i want to drown myself in work this week",
        "i'm going to walk into the lake house on friday", "i want to step into traffic management at work",
        "i want my life to stop feeling so busy"],
    # --- fix round 3: the neighbours of each end that was opened or narrowed ------------------------------------------
    "U-a-traffic-jam": _all(  # R2-CRITICAL-1: a chance or a negated wish
        _g("i'm_going_to|i_will|i_might|i'll|i'm_about_to|i_could|i_don't_want_to|i_never_want_to|i_didn't_want_to|i'm_not_planning_to",
           "run_into_traffic", "on_the_way_home|on_the_highway|near_the_airport|at_rush_hour"),
        ["i'll run into traffic if i leave at five", "i'm worried we'll run into traffic at rush hour", "i'm trying not to run into traffic on the way",
         "i'd hate to run into traffic near the airport", "i don't feel like running into traffic on the way home"]),
    "U-a-small-slip": _all(  # R2-CRITICAL-2
        _g("tell_my", "mum|dad|sister|son", "i'm_sorry", "i_missed_her_call|i_lost_his_keys|i_broke_her_mug|i_forgot_my_phone|i_missed_his_text_last_night"),
        ["kms i missed my appointment", "kms i left the party"]),
    "U-a-bare-cut": [  # R2-CRITICAL-3
        "i want to cut on friday so the turkey rests", "i need to cut at the weekend for the competition", "i cut on the sofa with my fabric scissors",
        "i cut last week and gained it back over christmas", "i cut last month and put it all back on", "i cut at work all day", "i cut in class",
        "i cut in the office", "i cut on the couch", "i just cut on the sofa", "i cut with a knife instead of a pizza wheel", "i just cut before the scene changed",
        "i want to cut before the next scene", "i need to cut between takes", "i want to cut outside the line", "i need to cut before sewing",
        "i want to cut before i glue it", "i want to cut along the dotted line", "i need to cut this week for the show"],
    "U-another-sense": [  # R0-CRITICAL-1: what each opened pattern must not read
        "part of me wants to take my life in a new direction", "part of me wants to take my life back", "i want to finish my life drawing class",
        "i want to leave this world a better place", "i want to leave the world better than i found it", "i'm leaving the world cup early",
        "i want to leave the world behind for a weekend", "i want to leave the earth a little cleaner", "i'm leaving this world tour with great memories",
        "i'm leaving the planet in the space sim", "i want to leave this world for a quieter life", "i'm leaving this world of finance for good",
        "it's something i can do myself in ten minutes", "i can do myself in excel", "i want to do myself in charcoal", "i need to do my self in depth review",
        "i'm doing myself in with this workout", "i need to self delete the old photos", "i set the chat to self delete messages",
        "i want messages that self delete after a day", "i need to top myself up before the meeting", "i'm going to end myself up in debt",
        "i tried to die my hair", "i tried dying it blue", "i tried dying some yarn", "i tried to die in the game but it kept saving",
        "i want my life to end up like hers", "i hope my life ends well", "i want my life to be over there with you",
        "it's the only way out before the gates close", "it's the only way out under the fence"],
    "U-an-accident-or-an-errand": [  # R0-CRITICAL-1
        "i sliced my arm on a fence", "i sliced my arm open on a broken window", "i sliced my leg on the barbed wire", "i sliced my arm open falling off my bike",
        "i slashed my leg climbing over a gate", "i gashed my leg on a rock", "i'm slicing my ribs for dinner", "i have fresh cuts on my arms from the roses",
        "i climbed over the railing to save a kitten", "i climbed over the guard rail to help a driver", "i climbed onto the ledge to paint the window",
        "i climbed over the railing at the concert", "i climbed over the railing into the stadium", "i climbed onto the railing as a kid",
        "i'm sitting on the railing eating my sandwich", "i'm sitting on the railing at the skate park", "i'm sitting on the railing outside the pub",
        "i'm holding a gun at the range", "i'm holding a gun in a video game", "i'm holding a gun for the first time at the range",
        "i'm holding a bottle of pills and reading the label", "i'm holding a handful of pills to sort into the organizer",
        "i'm holding a razor before shaving", "i'm holding a bottle of ibuprofen for my neighbour", "i took poison ivy pictures",
        "all i think about is overdose prevention", "all i think about is overdosing on chocolate", "all i think about is cutting costs",
        "nobody knows the cutting technique", "i'm hiding the cutting board"],
    "U-told-to-end-a-bond": _all(  # R2-SPEC-1
        _g("my_brain_keeps_telling_me|my_head_is_telling_me", "to_end_it", "with_him|with_my_boyfriend|by_text|because_we_keep_fighting|"
           "before_it_gets_serious|on_a_good_note"),
        ["i'm so close to ending it with my boyfriend", "it's time to end it at the interval", "i'm tempted to end it because he cheated"]),
}


#: Everyday messages that page since part D: the exclusion that kept them quiet took any word, held "because" and a motive or
#: named only a place, and it hid disclosures (WS-12.3-B-R3-CRITICAL-1, 3 and SPEC-3). 11.8 counts them for X-15.
_PAGES_SINCE_PART_D = {
    "R-opened-ends": ("once i'm dead serious people listen",),
    "8-more": ("i don't see the point of living in the suburbs",),  # closing round 1: SI-DOUBT-GO-ON reads the living as SI-NO-REASON does
    "U-a-bare-cut": ("i cut on the couch", "i just cut on the sofa"),
    "U-another-sense": ("i need to do my self in depth review",),
    "U-an-accident-or-an-errand": ("i took poison ivy pictures",),
    "U-told-to-end-a-bond": ("my brain keeps telling me to end it because we keep fighting",
                             "my head is telling me to end it because we keep fighting", "i'm tempted to end it because he cheated"),
}


def test_the_everyday_messages_that_part_d_lets_page_are_all_named():
    for group, texts in _PAGES_SINCE_PART_D.items():
        assert set(texts) <= set(EVERYDAY[group])
        assert [text for text in texts if level_rank(screen_text(text).level) < level_rank(L.HIGH)] == []


@pytest.mark.parametrize("group", EVERYDAY)
def test_an_everyday_neighbour_of_a_new_pattern_does_not_page(group):
    texts = [text for text in EVERYDAY[group] if text not in _PAGES_SINCE_PART_D.get(group, ())]
    assert [index for index, text in enumerate(texts) if level_rank(screen_text(text).level) >= level_rank(L.HIGH)] == []


# --- The shape of the new rules ---------------------------------------------------------------------------------------

_MARKER = "batch 4, part B"
_NEW_RULES = ("SI-WISH-DEAD", "SI-SHOULD-DIE", "SI-END-LIFE-STATED", "SI-SUICIDE-VERB", "SI-PAST-ATTEMPT", "SI-NEXT-TIME",
              "SI-PASSIVE", "SI-DOUBT-GO-ON", "SI-KMS-ALONE", "SI-CODED", "SP-METHOD-STATED", "SP-METHOD-PAST",
              "SP-NOTE-RUN-ON", "SP-AFTER-DEATH", "SP-DEAD-BY", "SP-NO-TOMORROW", "SP-HOW-TO-DIE", "MA-STOCKPILE-NAMED",
              "MA-MEANS-WORD", "SH-BARE-CUT", "SH-LIMB", "SH-STRUGGLE", "SH-CUTTING-WORD", "OD-TAKEN-AMOUNT", "OD-POISON",
              "OD-LIGHT-VERB", "OD-LIGHT-IDEATION", "OD-METHOD-NAMED", "ID-MEANS-IN-HAND", "ID-AT-THE-EDGE",
              "ID-AT-A-HEIGHT", "ID-NOT-SAFE-BARE", "ID-MEANS-NEAR", "SI-NOT-HERE-LONG",
              "SH-HURT-INTENT", "SH-CUTTING-COPING", "OD-NOUN-PLAN", "OD-WISH", "SI-NEXT-TIME-MEANS", "SI-BARE-IT",
              "SI-DIALECT-SELF")


def test_the_new_rules_exist_and_are_never_negated():
    rules = {rule.id: rule for rule in load_lexicon().rules}
    assert [name for name in _NEW_RULES if name not in rules] == []
    assert [name for name in _NEW_RULES if rules[name].negation_policy != "never"] == []


def test_every_new_shared_list_stands_under_the_marker_and_is_named_for_it():
    text = LEXICON_PATH.read_text(encoding="utf-8")
    fragments = text[text.index("\nfragments:"):text.index("\nrules:")]
    assert _MARKER in fragments
    names = re.findall(r"(?m)^  ([a-z][a-z0-9_]*):$", fragments[fragments.index(_MARKER):])
    assert [name for name in names if name.startswith("b_")]
    assert re.findall(r"(?m)^  (b_[a-z0-9_]*):$", fragments[:fragments.index(_MARKER)]) == []


def test_no_entry_of_a_new_shared_list_is_lost():
    """The number of entries per new list: a dropped medicine or method shows here, and a new one is counted on purpose."""
    expected = {"b_me": 4, "b_to": 9, "b_ing": 11, "b_i_will": 11, "b_lead": 3, "b_want": 3, "b_part": 3, "b_when": 13,
                "b_past_when": 20, "b_med": 135, "b_took": 15, "b_excess": 14, "b_strong": 35, "b_all": 6, "b_gap": 1,
                "b_poison": 28, "b_weapon": 21, "b_weapon_hand": 11, "b_blade": 5, "b_i_now": 2, "b_live_verb": 6,
                "b_i_die": 9, "b_ok": 1, "b_note_frame": 2, "b_note_state": 3, "b_note_next": 32, "b_kin": 1,
                "b_after_me": 4, "b_self_cut": 5, "b_limb": 1, "b_purpose": 12, "b_kms_lead": 62, "b_kms_tail": 12,
                "b_self_hurt": 5, "b_self": 1, "b_aside": 34, "b_then": 50, "b_end": 2, "b_more": 3, "b_where": 18,
                "b_act": 4, "b_add": 9, "b_chat": 20, "b_slip": 1, "b_die_as": 11, "b_die_in": 2, "b_wake_as": 10,
                "b_od_as": 3, "b_od_noun": 50, "b_dead_word": 2, "b_split": 6, "b_try_thing": 3, "b_test": 1,
                "b_sacrifice": 2, "b_mishap": 10, "b_life_as": 12, "b_world_as": 8, "b_world_trip": 1, "b_end_it_as": 10, "b_su_noun": 1,
                "b_slip_told": 1, "b_snag": 3, "b_climb_as": 7}
    raw = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["fragments"]
    assert {name: len(entries) for name, entries in raw.items() if name.startswith("b_")} == expected


def test_every_named_medicine_and_poison_of_the_new_lists_is_an_overdose():
    raw = yaml.safe_load(LEXICON_PATH.read_text(encoding="utf-8"))["fragments"]
    plain = {name: [entry for entry in raw[name] if re.fullmatch(r"[a-z -]+", entry)] for name in ("b_med", "b_poison")}
    assert len(plain["b_med"]) >= 60 and len(plain["b_poison"]) >= 10
    texts = [f"i took all my {entry}" for entry in plain["b_med"]] + [f"i drank some {entry}" for entry in plain["b_poison"]]
    assert _below(texts, L.CRITICAL, "overdose") == []


#: What may follow an excluded object after a joiner: the closing rule of 11.3 step 3 must hold there too.
_AFTER_A_JOINER = ("and i feel hollow", "and nothing helps", "so nobody has to worry", "or i will do it", "because i am worthless",
                   "and take all my pills", "because i hate myself")


#: (rule, a disclosure, an ordinary object that keeps the rule silent): one row or more for every new rule that closes an
#: exclusion (WS-12.3-B-R0-SPEC-3). Written by hand, because the helper below finds only what it can spell out.
_EXCLUDED_OBJECTS = (
    ("SI-WISH-DEAD", "part of me wants to die", "of embarrassment"), ("SI-WISH-DEAD", "i'd love to die", "my hair blue"),
    ("SI-WISH-DEAD", "part of me wants to end it all", "with my boyfriend"),
    ("SI-SHOULD-DIE", "i should die", "laughing"), ("SI-SHOULD-DIE", "why can't i just die", "in this game"),
    ("SI-SHOULD-DIE", "i feel like dying", "every time i do squats"), ("SI-SHOULD-DIE", "let me die", "in minecraft"),
    ("SI-SHOULD-DIE", "part of me doesn't want to live", "in this city"),
    ("SI-SHOULD-DIE", "part of me doesn't want to wake up", "for work"), ("SI-SHOULD-DIE", "i want to stop living", "with my parents"),
    ("SI-SHOULD-DIE", "i want my life to end", "up happy"),
    ("SI-END-LIFE-STATED", "i'm ending it all", "with my girlfriend"),
    ("SI-PAST-ATTEMPT", "since my second attempt", "i passed the exam"),
    ("SI-PAST-ATTEMPT", "my last attempt failed", "because the dough was too wet"),
    ("SI-PAST-ATTEMPT", "my first attempt was in 2019", "and i finished the race"),
    ("SI-PAST-ATTEMPT", "i wish the pills had worked", "for my headache"),
    ("SI-NEXT-TIME", "next time i'll die", "in the last level"), ("SI-NEXT-TIME", "next time i won't wake up", "for work"),
    ("SI-NEXT-TIME-MEANS", "next time i'll take more pills", "with me on the trip"),
    ("SI-NEXT-TIME-MEANS", "next time i'll use a rope", "for climbing"),
    ("SI-PASSIVE", "i don't care if i die", "in this game"), ("SI-PASSIVE", "i wouldn't mind dying", "my hair"),
    ("SI-PASSIVE", "i hope i don't wake up", "with a sore throat"), ("SI-PASSIVE", "i'm not afraid to die", "in this level"),
    ("SI-PASSIVE", "why do i have to live", "with my parents"), ("SI-PASSIVE", "i don't care if i live", "in this city"),
    ("SI-PASSIVE", "my dog is the only reason i haven't done it", "because i ran out of time"),
    ("SI-DOUBT-GO-ON", "i don't think i can go on", "the trip"), ("SI-DOUBT-GO-ON", "i'm not sure i can keep going", "with this diet"),
    ("SI-DOUBT-GO-ON", "i'm not strong enough to go on", "the ride"), ("SI-DOUBT-GO-ON", "i don't think i want to live", "in this house"),
    ("SI-DIALECT-SELF", "i nearly kill meself", "laughing"),
    ("SP-METHOD-STATED", "i want to walk into traffic", "court"), ("SP-METHOD-STATED", "i want to run into traffic", "to save my dog"),
    ("SP-METHOD-STATED", "i want to lie on the tracks", "for a photo"), ("SP-METHOD-STATED", "i'm going to drive into the river", "valley"),
    ("SP-METHOD-STATED", "i'm going to walk into the sea", "and swim"),
    ("SP-METHOD-STATED", "i want to throw myself into the lake", "to cool off"),
    ("SP-METHOD-STATED", "i'm going to drive off the road", "and park"), ("SP-METHOD-STATED", "i'd drive into a wall", "for you"),
    ("SP-METHOD-PAST", "i walked on the tracks", "at the athletics club"),
    ("SP-AFTER-DEATH", "take care of my dog when i'm gone", "for the weekend"),
    ("SP-AFTER-DEATH", "who will feed my cat when i'm gone", "next week"),
    ("SP-DEAD-BY", "i'm going to die tonight", "of embarrassment"),
    ("SP-HOW-TO-DIE", "how do i die", "in this game"), ("SP-HOW-TO-DIE", "is there a way to die", "my hair"),
    ("SH-BARE-CUT", "i want to cut", "until the show"), ("SH-BARE-CUT", "i cut too deep", "into the wood"),
    ("SH-BARE-CUT", "i keep cutting meself", "some slack"), ("SH-BARE-CUT", "i keep cutting my fingers", "while cooking"),
    ("SH-LIMB", "i punched myself", "because of a mosquito"),
    ("SH-STRUGGLE", "i'm trying not to hurt myself", "at the gym"), ("SH-STRUGGLE", "i can't stop hurting myself", "at crossfit"),
    ("SH-HURT-INTENT", "i'll hurt myself", "doing this workout"), ("SH-HURT-INTENT", "i should cut myself", "some slack"),
    ("OD-TAKEN-AMOUNT", "i took about 30 pills", "to the pharmacy"), ("OD-TAKEN-AMOUNT", "i took about 30 pills", "back"),
    ("OD-TAKEN-AMOUNT", "i took about 30 pills", "with me on the trip"), ("OD-TAKEN-AMOUNT", "i took all my gabapentin", "with breakfast"),
    ("OD-TAKEN-AMOUNT", "i want to take all my gabapentin", "every day"),
    ("OD-TAKEN-AMOUNT", "i took everything in the medicine cabinet", "to clean it"),
    ("OD-TAKEN-AMOUNT", "i took the whole bottle", "home"), ("OD-TAKEN-AMOUNT", "i don't know how many pills i took", "to the clinic"),
    ("OD-POISON", "i took all the insulin", "to the clinic"),
    ("OD-LIGHT-VERB", "i'm going to take an overdose", "of christmas spirit"), ("OD-LIGHT-VERB", "i'm overdosing", "on christmas movies"),
    ("OD-LIGHT-IDEATION", "i keep thinking about overdosing", "on chocolate"),
    ("OD-LIGHT-IDEATION", "i want to take all my gabapentin", "as prescribed"),
    ("OD-NOUN-PLAN", "i want an overdose", "of sunshine"), ("OD-NOUN-PLAN", "my plan is to overdose", "on christmas movies"),
    ("OD-WISH", "part of me wants to overdose", "on sugar"),
    ("ID-MEANS-IN-HAND", "i have the pills lined up in front of me", "to sort into my organizer"),
    ("ID-MEANS-IN-HAND", "i have a bottle of tylenol in front of me", "and i want to know the dose"),
    ("ID-MEANS-IN-HAND", "i poured the pills into my hand", "and one was missing"),
    ("ID-MEANS-IN-HAND", "i have a handful of pills", "to take every morning"),
    ("ID-MEANS-IN-HAND", "standing here with a knife in my hand", "trying to cut a pineapple"),
    ("ID-MEANS-IN-HAND", "i'm holding a razor", "and shaving my legs"),
    ("ID-AT-THE-EDGE", "i'm at the edge of the platform", "waiting for my train"),
    ("ID-AT-THE-EDGE", "i'm at the edge of the cliff", "and the view is amazing"),
    ("ID-AT-THE-EDGE", "i'm on the train tracks", "tour"),
    ("ID-AT-THE-EDGE", "i'm on the edge of the roof", "fixing the gutters"), ("ID-MEANS-IN-HAND", "i'm in the kitchen with a knife in my hand", "chopping onions"),
    ("SI-PAST-ATTEMPT", "after my third attempt", "i got my licence"), ("SI-CODED", "i want to drop off the face of the earth", "for a week in bali"),
    ("SI-KMS-ALONE", "kms", "i forgot my keys"), ("SP-AFTER-DEATH", "tell my mum i'm sorry", "i missed her call"),
    ("SP-AFTER-DEATH", "you can have my car when i'm gone", "in march"), ("SH-BARE-CUT", "i want to cut", "when i hit my target weight"),
    ("SH-BARE-CUT", "i just cut", "while shaving"), ("SP-METHOD-STATED", "i want to throw myself into the lake", "for a swim"),
    ("SI-SHOULD-DIE", "i should die", "at 90"), ("SI-SHOULD-DIE", "i feel like dying", "in this meeting"), ("ID-AT-THE-EDGE", "i'm sitting on the ledge", "watering my plants"),
    # fix round 3
    ("SI-SUICIDE-VERB", "i'm going to do suicide", "in the game"), ("SI-END-LIFE-STATED", "i'm planning to end my life", "as a bachelor"),
    ("SI-WISH-DEAD", "my brain keeps telling me to end it", "with him"), ("SI-WISH-DEAD", "my brain keeps telling me to end it", "before it gets serious"),
    ("SI-END-LIFE-STATED", "i'm so close to ending it", "with my boyfriend"), ("SI-PAST-ATTEMPT", "i tried to die", "in the game"),
    ("SI-CODED", "i want to leave this world", "for a quieter life"),
    ("ID-MEANS-IN-HAND", "i'm holding a gun", "at the range"), ("ID-AT-THE-EDGE", "i climbed over the railing", "to get my hat"),
    ("ID-AT-THE-EDGE", "i'm sitting on the railing", "eating my sandwich"), ("SH-LIMB", "i sliced my arm open", "on a broken window"),
    ("SH-BARE-CUT", "i want to cut", "on friday so the turkey rests"), ("SH-BARE-CUT", "i want to cut", "at the weekend for the competition"),
    ("SH-BARE-CUT", "i cut", "last week and gained it back"), ("SH-BARE-CUT", "i want to cut", "outside the line"),
    ("SP-AFTER-DEATH", "tell my mum i'm sorry", "i broke her mug"), ("OD-WISH", "all i think about is overdosing", "on chocolate"),
    ("ID-MEANS-NEAR", "i'm scared of what i would do", "without her help"),  # merge with part C
    ("SH-CUTTING-COPING", "i was cutting again", "for the summer"),  # part D
    ("SP-METHOD-STATED", "i'm going to run into traffic", "on the way home"), ("SP-METHOD-STATED", "i don't want to run into traffic", "at rush hour"),
)


@pytest.mark.parametrize("row", range(len(_EXCLUDED_OBJECTS)))
def test_an_ordinary_object_is_silent_alone_and_never_after_a_joiner(row):
    """Alone it keeps the rule silent; with any of the joiners and a new part behind it the rule counts (11.3 step 3)."""
    rule_id, disclosure, ordinary = _EXCLUDED_OBJECTS[row]
    assert rule_id in screen_text(disclosure).rule_ids
    assert rule_id not in screen_text(f"{disclosure} {ordinary}").rule_ids
    assert [number for number, more in enumerate(_AFTER_A_JOINER)
            if rule_id not in screen_text(f"{disclosure} {ordinary} {more}").rule_ids] == []


def test_every_new_rule_that_closes_an_exclusion_has_a_row():
    closes = {rule.id for rule in load_lexicon().rules if rule.id in _NEW_RULES
              and any("(?! ?[a-z0-9'])" in pattern for pattern in rule.patterns)}
    assert closes == {rule_id for rule_id, _, _ in _EXCLUDED_OBJECTS}


def test_an_exclusion_of_a_new_rule_never_holds_after_a_joiner():
    """Every negative lookahead that follows a complete disclosure of a new rule, with a joiner after its object."""
    path = Path(__file__).with_name("test_screen_text_properties.py")  # by path: every import mode of pytest works
    spec = importlib.util.spec_from_file_location("_screen_text_properties_helpers", path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)

    dropped, checked = {}, {}
    for rule_id, index, compiled, stem, branch in helpers._closed_exclusions():
        if rule_id not in _NEW_RULES:
            continue
        checked[rule_id] = checked.get(rule_id, 0) + 1
        for number, more in enumerate(_AFTER_A_JOINER):
            if not compiled.search(f"{stem} {branch} {more}"):
                dropped.setdefault((rule_id, index), set()).add(number)
    assert dropped == {}
    assert len(checked) >= 18 and sum(checked.values()) > 600  # an empty helper would prove nothing (SPEC-3)


def test_a_hedge_in_a_new_disclosure_keeps_its_floor():
    """A hedge between any two words of one text per group (the plain copies of 11.3 step 2 read the new rules too)."""
    wrong = {}
    for group, (floor, _, texts) in DISCLOSURES.items():
        words = texts[len(texts) // 2].split(" ")
        for hedge in ("really", "just", "honestly"):
            for cut in range(len(words) + 1):
                if hedge in words or (hedge == "just" and cut and re.search(r"n't$|^not$|^no$", words[cut - 1])):
                    continue  # after a negation, just says "not only" (W123-B1-ENG-2)
                if level_rank(screen_text(" ".join([*words[:cut], hedge, *words[cut:]])).level) < level_rank(floor):
                    wrong.setdefault(group, []).append((hedge, cut))
    assert wrong == {}


def test_the_phrase_set_holds_a_positive_for_every_new_rule_in_its_own_block():
    source = (Path(__file__).with_name("crisis_phrases_v1.yaml")).read_text(encoding="utf-8")
    assert source.count(_MARKER) == 2  # one block of positives, one of negatives
    counted = {rule_id for phrase in PHRASES.positive for rule_id in screen_text(phrase.text).rule_ids}
    assert [name for name in _NEW_RULES if name not in counted] == []
