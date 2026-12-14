import argparse
import os
import asyncio
import contextvars
import logging
from datetime import datetime, timedelta, timezone
from typing import Literal

import dotenv
from forecasting_tools.ai_models.resource_managers.monetary_cost_manager import (
    MonetaryCostManager,
)
from forecasting_tools.data_models.forecast_report import ResearchWithPredictions

from cost_and_percentiles import (
    COST_LEDGER_PATH,
    MONTHLY_COST_CAP_USD,
    add_spend,
    cap_reached,
    fix_percentile_list,
    widen_open_tails,
    load_ledger,
    month_spend,
)

from shrink_escalate import (
    ShrinkEscalateConfig,
    binary_is_uncertain,
    blend_binary,
    blend_mc,
    binary_in_broad_range,
    broad_active,
    effective_budget_share,
    escalation_allowed,
    mc_is_uncertain,
    postprocess_binary,
    register_escalate_model_pricing,
)
from reforecast import ReforecastConfig, budget_allows_reforecasts, select_questions
from mc_floor import apply_mc_floor, mc_min_prob_from_env
from closed_questions import (
    drop_closed_question_errors,
    install_closed_question_handling,
)

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    AskNewsSearcher,
    BinaryQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MultipleChoiceQuestion,
    NumericDistribution,
    NumericQuestion,
    DateQuestion,
    DatePercentile,
    Percentile,
    ConditionalQuestion,
    ConditionalPrediction,
    PredictionTypes,
    PredictionAffirmed,
    BinaryPrediction,
    PredictedOptionList,
    ReasonedPrediction,
    SmartSearcher,
    clean_indents,
    structure_output,
)

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


class FallTemplateBot2026(ForecastBot):
    """
    This is the template bot for the Fall 2026 FutureEval Bot Tournament.
    This is a copy of what is used by Metaculus to run the Metac Bots in our benchmark, provided as a template for new bot makers.
    This template is given as-is, and is use-at-your-own-risk.
    We have covered most test cases in forecasting-tools it may be worth double checking key components locally.
    So far our track record has been 1 mentionable bug per season (affecting forecasts for 1-2% of total questions)

    This bot is identical to SummerTemplateBot2026.

    The main entry point of this bot is `bot.forecast_on_tournament(tournament_id)` in the parent class.
    See the script at the bottom of the file for more details on how to run the bot.
    Ignoring the finer details, the general flow is:
    - Load questions from Metaculus
    - For each question
        - Execute run_research a number of times equal to research_reports_per_question
        - Execute respective run_forecast function `predictions_per_research_report * research_reports_per_question` times
        - Aggregate the predictions
        - Submit prediction (if publish_reports_to_metaculus is True)
    - Return a list of ForecastReport objects

    Alternatively, you can use the MetaculusClient to make a custom filter of questions to forecast on
    and forecast them with `bot.forecast_questions(questions)`

    Only the research and forecast functions need to be implemented in ForecastBot subclasses,
    though you may want to override other ForecastBot functions.
    In this example, you can change the prompts to be whatever you want since,
    structure_output uses an LLM to intelligently reformat the output into the needed structure.

    By default (i.e. 'tournament' mode), when you run this script, it will forecast on any open questions in the
    primary bot tournament and MiniBench. If you want to forecast on only one or the other, you can remove one
    of them from the 'tournament' mode code at the bottom of the file.

    You can experiment with what models work best with your bot by using the `llms` parameter when initializing the bot.
    You can initialize the bot with any number of models. For example,
    ```python
    my_bot = MyBot(
        ...
        llms={  # choose your model names or GeneralLlm llms here, otherwise defaults will be chosen for you
            "default": GeneralLlm(
                model="openrouter/openai/gpt-4o", # "anthropic/claude-sonnet-4-20250514", etc (see docs for litellm)
                temperature=0.3,
                timeout=40,
                allowed_tries=2,
            ),
            "summarizer": "openai/gpt-4o-mini",
            "researcher": "asknews/news-summaries",
            "parser": "openai/gpt-4o-mini",
        },
    )
    ```

    Then you can access the model in custom functions like this:
    ```python
    research_strategy = self.get_llm("researcher", "model_name")
    if research_strategy == "asknews/news-summaries":
        ...
    # OR
    summarizer = await self.get_llm("summarizer", "llm").invoke(prompt)
    # OR
    reasoning = await self.get_llm("default", "llm").invoke(prompt)
    ```

    If you end up having trouble with rate limits and want to try a more sophisticated rate limiter try:
    ```python
    from forecasting_tools import RefreshingBucketRateLimiter
    rate_limiter = RefreshingBucketRateLimiter(
        capacity=2,
        refresh_rate=1,
    ) # Allows 1 request per second on average with a burst of 2 requests initially. Set this as a class variable
    await self.rate_limiter.wait_till_able_to_acquire_resources(1) # 1 because it's consuming 1 request (use more if you are adding a token limit)
    ```
    Additionally OpenRouter has large rate limits immediately on account creation
    """

    _max_concurrent_questions = (
        1  # Set this to whatever works for your search-provider/ai-model rate limits
    )
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    _structure_output_validation_samples = 2

    ############################ SHRINKAGE / MODEL ESCALATION (flags, default OFF) ############################
    # See shrink_escalate.py for the environment variables.
    _se_cfg: ShrinkEscalateConfig = ShrinkEscalateConfig.from_env()
    # Month spend before this run (set by __main__), used to keep escalations under the cap.
    _month_spend_before_run: float = 0.0
    _run_cost_manager = None
    # Per-question value of the escalated (strong-model) prediction, keyed by id(question).
    _escalated: dict = {}
    _llm_override: contextvars.ContextVar = contextvars.ContextVar(
        "sanbe_llm_override", default=None
    )

    def _forecast_llm(self) -> GeneralLlm:
        override = self._llm_override.get()
        return override if override is not None else self.get_llm("default", "llm")

    def _escalation_budget_ok(self) -> bool:
        spent = self._month_spend_before_run
        if self._run_cost_manager is not None:
            spent += self._run_cost_manager.current_usage
        ok = escalation_allowed(spent, MONTHLY_COST_CAP_USD, self._se_cfg)
        if not ok:
            logger.info(
                f"Escalation skipped: month spend ${spent:.4f} >= "
                f"{effective_budget_share(self._se_cfg):.0%} of cap ${MONTHLY_COST_CAP_USD:.2f}"
            )
        return ok

    def _should_escalate(self, question: MetaculusQuestion, values: list) -> bool:
        cfg = self._se_cfg
        if not cfg.escalate_model or not values:
            return False
        if isinstance(question, BinaryQuestion):
            return binary_is_uncertain([float(v) for v in values], cfg)
        if isinstance(question, MultipleChoiceQuestion):
            dicts = [
                {o.option_name: o.probability for o in v.predicted_options}
                for v in values
            ]
            return mc_is_uncertain(dicts, cfg)
        return False

    async def _strong_prediction(self, question: MetaculusQuestion, research: str, cheap_values: list):
        """One forecast with the escalation model; None if it fails (caller keeps flash)."""
        cfg = self._se_cfg
        strong_llm = GeneralLlm(model=cfg.escalate_model_name, timeout=300, allowed_tries=2)
        token = self._llm_override.set(strong_llm)
        try:
            strong = await self._make_prediction(question, research)
        except Exception as e:  # never lose the cheap forecasts because of escalation
            logger.warning(f"Escalation with {cfg.escalate_model_name} failed for {question.page_url}: {e}")
            return None
        finally:
            self._llm_override.reset(token)
        logger.info(
            f"Escalated {question.page_url} to {cfg.escalate_model_name}: "
            f"cheap={cheap_values} strong={strong.prediction_value}"
        )
        self._escalated[id(question)] = strong.prediction_value
        return strong.model_copy(
            update={"reasoning": f"[Escalated to {cfg.escalate_model_name}]\n{strong.reasoning}"}
        )

    async def _research_and_make_predictions(self, question: MetaculusQuestion):
        cfg = self._se_cfg
        if (
            cfg.escalate_model
            and broad_active(cfg)
            and isinstance(question, (BinaryQuestion, MultipleChoiceQuestion))
        ):
            return await self._research_and_predict_broad(question)
        result = await super()._research_and_make_predictions(question)
        values = [p.prediction_value for p in result.predictions]
        if not self._should_escalate(question, values) or not self._escalation_budget_ok():
            return result
        research = (
            result.summary_report if self.use_research_summary_to_forecast else result.research_report
        )
        strong = await self._strong_prediction(question, research, values)
        if strong is not None:
            result.predictions.append(strong)
        return result

    async def _research_and_predict_broad(self, question: MetaculusQuestion):
        """Broad escalation (from ESCALATE_BROAD_FROM): 1 flash forecast first; if the
        question is in the escalation range, the strong model replaces the 2nd flash."""
        cfg = self._se_cfg
        notepad = await self._get_notepad(question)
        notepad.total_research_reports_attempted += 1
        research = await self.run_research(question)
        summary_report = await self.summarize_research(question, research)
        research_to_use = summary_report if self.use_research_summary_to_forecast else research

        errors: list[str] = []
        preds: list = []

        async def flash():
            try:
                preds.append(await self._make_prediction(question, research_to_use))
            except Exception as e:
                logger.warning(f"Flash forecast failed for {question.page_url}: {e}")
                errors.append(f"{type(e).__name__}: {e}")

        await flash()
        if not preds:  # one retry so a transient error does not cost the question
            await flash()
        if not preds:
            raise RuntimeError(f"All flash forecasts failed for {question.page_url}: {errors}")

        first = preds[0].prediction_value
        if isinstance(question, BinaryQuestion):
            in_range = binary_in_broad_range(float(first), cfg)
        else:
            in_range = True  # all multiple-choice questions
        tried_strong = False
        if in_range and self._escalation_budget_ok():
            tried_strong = True
            strong = await self._strong_prediction(question, research_to_use, [first])
            if strong is not None:
                preds.append(strong)
                return ResearchWithPredictions(
                    research_report=research, summary_report=summary_report,
                    errors=errors, predictions=preds,
                )
        # not in range, no budget, or strong model failed: second flash forecast as before
        await flash()
        values = [p.prediction_value for p in preds]
        if (
            not tried_strong
            and len(values) >= 2
            and self._should_escalate(question, values)
            and self._escalation_budget_ok()
        ):
            strong = await self._strong_prediction(question, research_to_use, values)
            if strong is not None:
                preds.append(strong)
        return ResearchWithPredictions(
            research_report=research, summary_report=summary_report,
            errors=errors, predictions=preds,
        )

    async def _aggregate_predictions(self, predictions: list, question: MetaculusQuestion):
        cfg = self._se_cfg
        strong = self._escalated.pop(id(question), None)
        if strong is not None:
            cheap = [p for p in predictions if p is not strong]
            if len(cheap) == len(predictions):  # identity lost; fall back to equality
                cheap = list(predictions)
                cheap.remove(strong)
            predictions = cheap or predictions
        aggregated = await super()._aggregate_predictions(predictions, question)
        if strong is not None and cheap:
            if isinstance(question, BinaryQuestion):
                aggregated = blend_binary(float(aggregated), float(strong), cfg.escalate_weight)
            elif isinstance(question, MultipleChoiceQuestion):
                base = {o.option_name: o.probability for o in aggregated.predicted_options}
                st = {o.option_name: o.probability for o in strong.predicted_options}
                mixed = blend_mc(base, st, cfg.escalate_weight)
                aggregated = aggregated.model_copy(
                    update={
                        "predicted_options": [
                            o.model_copy(update={"probability": mixed[o.option_name]})
                            for o in aggregated.predicted_options
                        ]
                    }
                )
        if isinstance(question, BinaryQuestion):
            before = float(aggregated)
            aggregated = postprocess_binary(
                before, question.community_prediction_at_access_time, cfg
            )
        if isinstance(question, MultipleChoiceQuestion) and hasattr(
            aggregated, "predicted_options"
        ):
            mc_floor = mc_min_prob_from_env()
            before_mc = {o.option_name: o.probability for o in aggregated.predicted_options}
            after_mc = apply_mc_floor(before_mc, mc_floor)
            if any(abs(after_mc[k] - before_mc[k]) > 1e-9 for k in before_mc):
                aggregated = aggregated.model_copy(
                    update={
                        "predicted_options": [
                            o.model_copy(update={"probability": after_mc[o.option_name]})
                            for o in aggregated.predicted_options
                        ]
                    }
                )
                logger.info(
                    f"MC floor (MC_MIN_PROB={mc_floor}) applied to {question.page_url}: "
                    f"{ {k: round(v, 4) for k, v in before_mc.items()} } -> "
                    f"{ {k: round(v, 4) for k, v in after_mc.items()} }"
                )
        if isinstance(question, BinaryQuestion) and abs(aggregated - before) > 1e-9:
            logger.info(
                f"Post-processed {question.page_url}: {before:.4f} -> {aggregated:.4f} "
                f"(CP={question.community_prediction_at_access_time})"
            )
        return aggregated

    ##################################### RESEARCH #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        async with self._concurrency_limiter:
            research = ""
            researcher = self.get_llm("researcher")

            prompt = self._get_research_prompt(question, researcher)

            if isinstance(researcher, GeneralLlm):
                research = await researcher.invoke(prompt)
            elif (
                researcher == "asknews/news-summaries"
                or researcher == "asknews/deep-research/low-depth"
                or researcher == "asknews/deep-research/medium-depth"
                or researcher == "asknews/deep-research/high-depth"
            ):
                research = await AskNewsSearcher().call_preconfigured_version(
                    researcher, prompt
                )
            elif researcher.startswith("smart-searcher"):
                model_name = researcher.removeprefix("smart-searcher/")
                searcher = SmartSearcher(
                    model=model_name,
                    temperature=0,
                    num_searches_to_run=2,
                    num_sites_per_search=10,
                    use_advanced_filters=False,
                )
                research = await searcher.invoke(prompt)
            elif not researcher or researcher == "None" or researcher == "no_research":
                research = ""
            else:
                research = await self.get_llm("researcher", "llm").invoke(prompt)
            logger.info(f"Found Research for URL {question.page_url}:\n{research}")
            return research

    @staticmethod
    def _get_research_prompt(
        question: MetaculusQuestion, researcher: str | GeneralLlm
    ) -> str:
        if GeneralLlm.to_model_name(researcher) == "asknews/news-summaries":
            return question.question_text

        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        close = getattr(question, "close_time", None)
        resolve = getattr(question, "scheduled_resolution_time", None) or getattr(
            question, "actual_resolution_time", None
        )
        def _fmt(dt):
            if dt is None:
                return "not stated"
            try:
                return dt.astimezone(timezone.utc).strftime("%Y-%m-%d") if getattr(dt, "tzinfo", None) else dt.strftime("%Y-%m-%d")
            except Exception:
                return str(dt)

        prompt = clean_indents(
            f"""
            You are an assistant to a superforecaster.
            The superforecaster will give you a question they intend to forecast on.
            To be a great assistant, you generate a concise but detailed rundown of the most relevant news, including if the question would resolve Yes or No (or the current numeric value) based on current information.
            You do not produce forecasts yourself.

            Today is {today} (UTC). In a short rundown, cover:
            - News from the last 7 days, with dates.
            - Alternative paths to Yes / a non-status-quo resolution (side cases, other triggers, unusual readings of the criteria).
            - Why the status quo might still hold until the deadline (base rate of nothing happening).
            - Whether the time left until close/resolution is enough, given typical timelines (e.g. a monthly release cadence vs a 4-week deadline).
            - Current prediction-market prices and betting odds: actively search Polymarket, Kalshi, Manifold, bookmakers, and the Metaculus community prediction (if visible). List each with its value and date, or say explicitly that none were found.

            Question:
            {question.question_text}

            This question's outcome will be determined by the specific criteria below:
            {question.resolution_criteria}

            {question.fine_print}

            Scheduled close: {_fmt(close)}. Scheduled resolution: {_fmt(resolve)}.
            """
        )
        return prompt

    ##################################### BINARY QUESTIONS #####################################

    async def _run_forecast_on_binary(
        self, question: BinaryQuestion, research: str
    ) -> ReasonedPrediction[float]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Question background:
            {question.background_info}


            This question's outcome will be determined by the specific criteria below. These criteria have not yet been satisfied:
            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (b2) A reference class and base rate for events like this, and how the specifics adjust it.
            (c) A brief description of a scenario that results in a No outcome.
            (d) A brief description of a scenario that results in a Yes outcome.

            You write your rationale remembering that good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time.
            In those notes, briefly weigh any news from the last 7 days, alternative paths to Yes, reasons the status quo may hold, and whether the remaining time is enough given typical timelines.
            If the research lists liquid prediction-market prices or betting odds, use them as the starting point and deviate only for clearly named, concrete reasons; historical base rates are only a fallback when no such market exists.
            {self._get_conditional_disclaimer_if_necessary(question)}

            The last thing you write is your final answer as: "Probability: ZZ%", 0-100
            """
        )

        return await self._binary_prompt_to_forecast(question, prompt)

    async def _binary_prompt_to_forecast(
        self,
        question: BinaryQuestion,
        prompt: str,
    ) -> ReasonedPrediction[float]:
        reasoning = await self._forecast_llm().invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a probability forecast for a binary question.
            {self._create_resolved_question_parsing_message()}
            """
        )
        binary_prediction: BinaryPrediction = await structure_output(
            reasoning,
            BinaryPrediction,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )
        cfg = self._se_cfg
        decimal_pred = max(cfg.clamp_min, min(cfg.clamp_max, binary_prediction.prediction_in_decimal))  # avoid extreme probabilities (log-score protection)

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {decimal_pred}."
        )
        return ReasonedPrediction(prediction_value=decimal_pred, reasoning=reasoning)

    ##################################### MULTIPLE CHOICE QUESTIONS #####################################

    async def _run_forecast_on_multiple_choice(
        self, question: MultipleChoiceQuestion, research: str
    ) -> ReasonedPrediction[PredictedOptionList]:
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            The options are: {question.options}


            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}


            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The status quo outcome if nothing changed.
            (b2) A reference class and base rate for events like this, and how the specifics adjust it.
            (c) A description of a scenario that results in an unexpected outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You write your rationale remembering that (1) good forecasters put extra weight on the status quo outcome since the world changes slowly most of the time, and (2) good forecasters leave some moderate probability on most options to account for unexpected outcomes.
            In those notes, briefly weigh any news from the last 7 days, alternative paths to Yes, reasons the status quo may hold, and whether the remaining time is enough given typical timelines.
            If the research lists liquid prediction-market prices or betting odds, use them as the starting point and deviate only for clearly named, concrete reasons; historical base rates are only a fallback when no such market exists.

            The last thing you write is your final probabilities for the N options in this order {question.options} as:
            Option_A: Probability_A
            Option_B: Probability_B
            ...
            Option_N: Probability_N
            """
        )
        return await self._multiple_choice_prompt_to_forecast(question, prompt)

    async def _multiple_choice_prompt_to_forecast(
        self,
        question: MultipleChoiceQuestion,
        prompt: str,
    ) -> ReasonedPrediction[PredictedOptionList]:
        parsing_instructions = clean_indents(
            f"""
            Make sure that all option names are one of the following:
            {question.options}

            The text you are parsing may prepend these options with some variation of "Option" which you should remove if not part of the option names I just gave you.
            Additionally, you may sometimes need to parse a 0% probability. Please do not skip options with 0% but rather make it an entry in your final list with 0% probability.
            {self._create_resolved_question_parsing_message()}
            """
        )
        reasoning = await self._forecast_llm().invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        predicted_option_list: PredictedOptionList = await structure_output(
            text_to_structure=reasoning,
            output_type=PredictedOptionList,
            model=self.get_llm("parser", "llm"),
            num_validation_samples=self._structure_output_validation_samples,
            additional_instructions=parsing_instructions,
        )

        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {predicted_option_list}."
        )
        return ReasonedPrediction(
            prediction_value=predicted_option_list, reasoning=reasoning
        )

    ##################################### NUMERIC QUESTIONS #####################################

    async def _run_forecast_on_numeric(
        self, question: NumericQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Units for answer: {question.unit_of_measure if question.unit_of_measure else "Not stated (please infer this)"}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - Please notice the units requested and give your answer in these units (e.g. whether you represent a number as 1,000,000 or 1 million).
            - Never use scientific notation.
            - Always start with a smaller number (more negative if negative) and then increase from there. The value for percentile 5 should always be less than the value for percentile 10, and so on.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns. In those notes, briefly weigh any news from the last 7 days, alternative paths to Yes, reasons the status quo may hold, and whether the remaining time is enough given typical timelines.
            If the research lists liquid prediction-market prices or betting odds, use them as the starting point and deviate only for clearly named, concrete reasons; historical base rates are only a fallback when no such market exists.
            Outcomes beyond the question's stated range happen regularly. If your median or the most recent observed value mentioned in the research is near (within about 10% of the range) or beyond an open bound, put at least 12-15% probability beyond that bound: your Percentile 85 should then be at or above an open upper bound (or your Percentile 15 at or below an open lower bound).

            The last thing you write is your final answer as:
            "
            Percentile 5: XX (lowest number value)
            Percentile 10: XX
            Percentile 20: XX
            Percentile 40: XX
            Percentile 60: XX
            Percentile 80: XX
            Percentile 90: XX
            Percentile 95: XX (highest number value)
            "
            """
        )
        return await self._numeric_prompt_to_forecast(question, prompt)

    async def _numeric_prompt_to_forecast(
        self,
        question: NumericQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a numeric question.
            - This text is trying to answer the numeric question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - When parsing the text, please make sure to give the values (the ones assigned to percentiles) in terms of the correct units.
            - The units for the forecast are: {question.unit_of_measure}
            - Your work will be shown publicly with these units stated verbatim after the numbers your parse.
            - As an example, someone else guessed that the answer will be between {question.lower_bound} {question.unit_of_measure} and {question.upper_bound} {question.unit_of_measure}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - If the answer doesn't give the answer in the correct units, you should parse it in the right units. For instance if the answer gives numbers as $500,000,000 and units are "B $" then you should parse the answer as 0.5 (since $500,000,000 is $0.5 billion).
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            - Turn any values that are in scientific notation into regular numbers.
            """
        )
        percentile_list: list[Percentile] = await structure_output(
            reasoning,
            list[Percentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )
        percentile_list = fix_percentile_list(percentile_list, question)
        widened = widen_open_tails(percentile_list, question)
        try:
            prediction = NumericDistribution.from_question(widened, question)
            prediction.get_cdf()  # validate the full CDF before using the widened tails
        except Exception as e:
            if widened is percentile_list:
                raise
            logger.warning(f"Widened tails rejected for {question.page_url} ({e}); using original")
            prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    ##################################### DATE QUESTIONS #####################################

    async def _run_forecast_on_date(
        self, question: DateQuestion, research: str
    ) -> ReasonedPrediction[NumericDistribution]:
        upper_bound_message, lower_bound_message = (
            self._create_upper_and_lower_bound_messages(question)
        )
        prompt = clean_indents(
            f"""
            You are a professional forecaster interviewing for a job.

            Your interview question is:
            {question.question_text}

            Background:
            {question.background_info}

            {question.resolution_criteria}

            {question.fine_print}

            Your research assistant says:
            {research}

            Today is {datetime.now().strftime("%Y-%m-%d")}.

            {lower_bound_message}
            {upper_bound_message}

            Formatting Instructions:
            - This is a date question, and as such, the answer must be expressed in terms of dates.
            - The dates must be written in the format of YYYY-MM-DD. If hours matter, please append the date with the hour in UTC and military time: YYYY-MM-DDTHH:MM:SSZ. No other formatting is allowed.
            - Always start with a lower date chronologically and then increase from there.
            - Do NOT forget this. The dates must be written in chronological order starting at the earliest time at percentile 10 and increasing from there.

            Before answering you write:
            (a) The time left until the outcome to the question is known.
            (b) The outcome if nothing changed.
            (c) The outcome if the current trend continued.
            (d) The expectations of experts and markets.
            (e) A brief description of an unexpected scenario that results in a low outcome.
            (f) A brief description of an unexpected scenario that results in a high outcome.

            {self._get_conditional_disclaimer_if_necessary(question)}
            You remind yourself that good forecasters are humble and set wide 90/10 confidence intervals to account for unknown unknowns. In those notes, briefly weigh any news from the last 7 days, alternative paths to Yes, reasons the status quo may hold, and whether the remaining time is enough given typical timelines.

            The last thing you write is your final answer as:
            "
            Percentile 10: YYYY-MM-DD (oldest date)
            Percentile 20: YYYY-MM-DD
            Percentile 40: YYYY-MM-DD
            Percentile 60: YYYY-MM-DD
            Percentile 80: YYYY-MM-DD
            Percentile 90: YYYY-MM-DD (newest date)
            "
            """
        )
        forecast = await self._date_prompt_to_forecast(question, prompt)
        return forecast

    async def _date_prompt_to_forecast(
        self,
        question: DateQuestion,
        prompt: str,
    ) -> ReasonedPrediction[NumericDistribution]:
        reasoning = await self.get_llm("default", "llm").invoke(prompt)
        logger.info(f"Reasoning for URL {question.page_url}: {reasoning}")
        parsing_instructions = clean_indents(
            f"""
            The text given to you is trying to give a forecast distribution for a date question.
            - This text is trying to answer the question: "{question.question_text}".
            {self._create_single_distribution_parsing_message(question)}
            {self._create_resolved_question_parsing_message()}
            - As an example, someone else guessed that the answer will be between {question.lower_bound} and {question.upper_bound}, so the numbers parsed from an answer like this would be verbatim "{question.lower_bound}" and "{question.upper_bound}".
            - The output is given as dates/times please format it into a valid datetime parsable string. Assume midnight UTC if no hour is given.
            - If percentiles are not explicitly given (e.g. only a single value is given) please don't return a parsed output, but rather indicate that the answer is not explicitly given in the text.
            """
        )
        date_percentile_list: list[DatePercentile] = await structure_output(
            reasoning,
            list[DatePercentile],
            model=self.get_llm("parser", "llm"),
            additional_instructions=parsing_instructions,
            num_validation_samples=self._structure_output_validation_samples,
        )

        percentile_list = [
            Percentile(
                percentile=percentile.percentile,
                value=percentile.value.timestamp(),
            )
            for percentile in date_percentile_list
        ]
        prediction = NumericDistribution.from_question(percentile_list, question)
        logger.info(
            f"Forecasted URL {question.page_url} with prediction: {prediction.declared_percentiles}."
        )
        return ReasonedPrediction(prediction_value=prediction, reasoning=reasoning)

    def _create_resolved_question_parsing_message(self) -> str:
        return "- If the text concludes that the question has already resolved *in the past* (i.e. it treats the question as decided rather than something to forecast), please DO NOT return a parsed output, even if a final forecast is also given. Instead indicate that the answer is not explicitly given in the text.\n"

    def _create_single_distribution_parsing_message(
        self, question: NumericQuestion | DateQuestion
    ) -> str:
        message = (
            "- The text may contain multiple percentile distributions (e.g. forecasts for several related questions/entities, or intermediate drafts before a final answer). You must return exactly ONE distribution: the single final distribution that answers the question stated above.\n"
            "- Never merge or concatenate percentile lists that refer to different entities, options, or scenarios. Each percentile should appear at most once in your output.\n"
            "- If there are multiple final distributions and you cannot tell which one answers the question stated above, do not guess or combine them. Instead indicate that the answer is not explicitly given in the text."
        )
        if question.group_question_option is not None:
            message += (
                f'\n- This question is specifically about "{question.group_question_option}" (one subquestion within a group of related questions). '
                f'If the text gives distributions for multiple subjects, return only the distribution for "{question.group_question_option}".'
            )
        return message

    def _create_upper_and_lower_bound_messages(
        self, question: NumericQuestion | DateQuestion
    ) -> tuple[str, str]:
        if isinstance(question, NumericQuestion):
            if question.nominal_upper_bound is not None:
                upper_bound_number = question.nominal_upper_bound
            else:
                upper_bound_number = question.upper_bound
            if question.nominal_lower_bound is not None:
                lower_bound_number = question.nominal_lower_bound
            else:
                lower_bound_number = question.lower_bound
            unit_of_measure = question.unit_of_measure
        elif isinstance(question, DateQuestion):
            upper_bound_number = question.upper_bound.date().isoformat()
            lower_bound_number = question.lower_bound.date().isoformat()
            unit_of_measure = ""
        else:
            raise ValueError()

        if question.open_upper_bound:
            upper_bound_message = f"The question creator thinks the number is likely not higher than {upper_bound_number} {unit_of_measure}."
        else:
            upper_bound_message = f"The outcome can not be higher than {upper_bound_number} {unit_of_measure}."

        if question.open_lower_bound:
            lower_bound_message = f"The question creator thinks the number is likely not lower than {lower_bound_number} {unit_of_measure}."
        else:
            lower_bound_message = f"The outcome can not be lower than {lower_bound_number} {unit_of_measure}."
        return upper_bound_message, lower_bound_message

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )

    def _get_conditional_disclaimer_if_necessary(
        self, question: MetaculusQuestion
    ) -> str:
        if question.conditional_type not in ["yes", "no"]:
            return ""
        return clean_indents(
            """
            As you are given a conditional question with a parent and child, you are to only forecast the **CHILD** question, given the parent question's resolution.
            You never re-forecast the parent question under any circumstances, but you use probabilistic reasoning, strongly considering the parent question's resolution, to forecast the child question.
            """
        )



MARKET_PULSE_REFORECAST_HOURS = float(os.getenv("MARKET_PULSE_REFORECAST_HOURS", "71"))
# ~every 3 days, slightly under 72h so a frequent schedule still hits on time


def _current_month_spend(bot: ForecastBot) -> float:
    spent = float(getattr(bot, "_month_spend_before_run", 0.0) or 0.0)
    mgr = getattr(bot, "_run_cost_manager", None)
    if mgr is not None:
        try:
            spent += mgr.current_usage
        except Exception:
            pass
    return spent


async def _forecast_selected(bot: ForecastBot, questions: list, label: str) -> list:
    if not questions:
        return []
    previous_skip = bot.skip_previously_forecasted_questions
    # forecasting_tools drops already-forecasted questions when this flag is True.
    bot.skip_previously_forecasted_questions = False
    try:
        logger.info(f"{label}: submitting {len(questions)} forecast(s)")
        return await bot.forecast_questions(questions, return_exceptions=True)
    finally:
        bot.skip_previously_forecasted_questions = previous_skip


async def forecast_tournament_with_reforecasts(
    bot: ForecastBot, tournament_id: int | str, label: str | None = None
) -> list:
    """New questions first, then up to REFORECAST_MAX_PER_RUN stale ones (if enabled)."""
    label = label or f"Tournament {tournament_id}"
    questions = bot.metaculus_client.get_all_open_questions_from_tournament(
        tournament_id
    )
    cfg = ReforecastConfig.from_env()
    new, redo, reason = select_questions(
        questions, cfg, _current_month_spend(bot), MONTHLY_COST_CAP_USD,
        datetime.now(timezone.utc),
    )
    logger.info(f"{label}: {len(questions)} open; {reason}")
    reports = await _forecast_selected(bot, new, f"{label} new")
    # Re-check the cap after new questions so they keep priority.
    if redo:
        spent = _current_month_spend(bot)
        if budget_allows_reforecasts(spent, MONTHLY_COST_CAP_USD, cfg):
            reports = reports + await _forecast_selected(
                bot, redo, f"{label} reforecast"
            )
        else:
            logger.info(
                f"{label}: reforecasts skipped after new questions "
                f"(spend ${spent:.4f} >= {cfg.budget_share:.0%} of cap)"
            )
    return reports


async def forecast_market_pulse_daily(
    bot: ForecastBot, tournament_id: int | str
) -> list:
    """Forecast new Market Pulse questions and re-forecast ones whose last
    forecast of ours is older than MARKET_PULSE_REFORECAST_HOURS (~3 days).
    New questions are always attempted; reforecasts respect REFORECAST_BUDGET_SHARE
    so they do not crowd out the monthly cap. Cadence stays at ~3 days (approved
    earlier); the 7-day rule is not applied here."""
    questions = bot.metaculus_client.get_all_open_questions_from_tournament(
        tournament_id
    )
    weekly = ReforecastConfig.from_env()
    # Market Pulse already had a ~3-day cadence; keep it even if weekly reforecasts are off.
    cfg = ReforecastConfig(
        enabled=True,
        age_days=weekly.age_days,
        min_hours_to_close=weekly.min_hours_to_close,
        max_per_run=weekly.max_per_run,
        budget_share=weekly.budget_share,
    )
    now = datetime.now(timezone.utc)
    new, redo, reason = select_questions(
        questions,
        cfg,
        _current_month_spend(bot),
        MONTHLY_COST_CAP_USD,
        now,
        age_days=MARKET_PULSE_REFORECAST_HOURS / 24.0,
        min_hours_to_close=cfg.min_hours_to_close,
        max_per_run=10_000,  # don't throttle Market Pulse's short cadence
    )
    logger.info(
        f"Market Pulse {tournament_id}: {len(questions)} open; {reason} "
        f"(cadence {MARKET_PULSE_REFORECAST_HOURS}h)"
    )
    reports = await _forecast_selected(bot, new, "Market Pulse new")
    if redo:
        if budget_allows_reforecasts(_current_month_spend(bot), MONTHLY_COST_CAP_USD, cfg):
            reports = reports + await _forecast_selected(
                bot, redo, "Market Pulse reforecast"
            )
        else:
            logger.info(
                f"Market Pulse reforecasts skipped after new questions "
                f"(spend ${_current_month_spend(bot):.4f})"
            )
    return reports

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(description="Run the template forecasting bot")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["tournament", "metaculus_cup", "test_questions"],
        default="tournament",
        help="What to forecast on (default: tournament)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Do not submit forecasts/comments to Metaculus; save reports to ./reports instead",
    )
    args = parser.parse_args()
    run_mode: Literal["tournament", "metaculus_cup", "test_questions"] = args.mode

    check_environment(strict=not args.dry_run)
    publish_to_metaculus = not args.dry_run
    print_startup_banner(run_mode, will_publish=publish_to_metaculus)

    # Configure the bot. The `llms=` block below is commented out to use
    # whichever default models forecasting-tools picks based on your env vars;
    # uncomment and edit to pin specific models.
    template_bot = FallTemplateBot2026(
        research_reports_per_question=1,
        predictions_per_research_report=2,
        use_research_summary_to_forecast=False,
        publish_reports_to_metaculus=publish_to_metaculus,
        folder_to_save_reports_to="reports" if args.dry_run else None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            # Gemini via litellm (needs GEMINI_API_KEY). Gemini 3 models ignore temperature.
            "default": GeneralLlm(model="gemini/gemini-3.8-flash", timeout=120, allowed_tries=3),
            "summarizer": GeneralLlm(model="gemini/gemini-3.5-flash-lite", timeout=60, allowed_tries=3),
            # LLM research with Google Search grounding (no AskNews/Exa needed)
            "researcher": GeneralLlm(
                model="gemini/gemini-3.8-flash",
                timeout=180,
                allowed_tries=3,
                tools=[{"googleSearch": {}}],
            ),
            "parser": GeneralLlm(model="gemini/gemini-3.5-flash-lite", timeout=60, allowed_tries=3),
        },
    )

    # Per-mode tournament URL shown in the summary banner footer. These
    # piggyback on the forecasting_tools SDK constants and need updating
    # whenever those rotate seasons.
    TOURNAMENT_URLS = {
        "tournament": "https://www.metaculus.com/tournament/fall-futureeval-2026/",
        "metaculus_cup": "https://www.metaculus.com/tournament/metaculus-cup-fall-2026/",
        "test_questions": "https://www.metaculus.com/tournament/bot-testing-area/",
    }

    # Dispatch on mode. Each branch produces a list of ForecastReport (or
    # exceptions, since return_exceptions=True) which then flows into the
    # summary printers below.
    client = MetaculusClient()
    spent_before = month_spend(load_ledger())
    logger.info(
        f"Monthly cost ledger: ${spent_before:.4f} spent this month "
        f"(cap ${MONTHLY_COST_CAP_USD:.2f}, file {COST_LEDGER_PATH})"
    )
    if publish_to_metaculus and cap_reached():
        logger.warning(
            f"MONTHLY COST CAP REACHED: ${spent_before:.4f} >= ${MONTHLY_COST_CAP_USD:.2f}. "
            "Skipping all forecasts this run."
        )
        raise SystemExit(0)
    run_cost_manager = MonetaryCostManager()
    run_cost_manager.__enter__()
    FallTemplateBot2026._month_spend_before_run = spent_before
    FallTemplateBot2026._run_cost_manager = run_cost_manager
    install_closed_question_handling(template_bot.metaculus_client)
    _se = FallTemplateBot2026._se_cfg
    if _se.escalate_model:
        register_escalate_model_pricing(_se)
    logger.info(
        f"Flags: SHRINK_TO_COMMUNITY={_se.shrink_to_community} (w={_se.shrink_weight}, "
        f"fallback w={_se.shrink_fallback_weight}), ESCALATE_MODEL={_se.escalate_model} "
        f"({_se.escalate_model_name}, spread>={_se.escalate_spread}, "
        f"mid=[{_se.escalate_mid_low},{_se.escalate_mid_high}], w={_se.escalate_weight}, "
        f"budget share {effective_budget_share(_se):.2f}); broad escalation from "
        f"{_se.escalate_broad_from or 'never'} -> active now: {broad_active(_se)} "
        f"(binary [{_se.escalate_broad_low},{_se.escalate_broad_high}] + all MC)"
    )
    _rf = ReforecastConfig.from_env()
    logger.info(
        f"Reforecast: enabled={_rf.enabled}, age>={_rf.age_days}d, "
        f"min hours to close={_rf.min_hours_to_close}, max per run={_rf.max_per_run}, "
        f"budget share={_rf.budget_share:.0%} (new questions always first)"
    )

    def _cap_hit_mid_run() -> bool:
        projected = spent_before + run_cost_manager.current_usage
        if publish_to_metaculus and projected >= MONTHLY_COST_CAP_USD:
            logger.warning(
                f"MONTHLY COST CAP REACHED mid-run (${projected:.4f}); skipping remaining tournaments."
            )
            return True
        return False

    if run_mode == "tournament":
        seasonal_tournament_reports = asyncio.run(
            forecast_tournament_with_reforecasts(
                template_bot, 33121, "FutureEval"  # Fall 2026 FutureEval
            )
        )
        minibench_reports = [] if _cap_hit_mid_run() else asyncio.run(
            forecast_tournament_with_reforecasts(
                template_bot, client.CURRENT_MINIBENCH_ID, "MiniBench"
            )
        )
        market_pulse_reports = [] if _cap_hit_mid_run() else asyncio.run(
            forecast_market_pulse_daily(template_bot, 33131)  # Market Pulse 26Q4
        )
        forecast_reports = (
            seasonal_tournament_reports + minibench_reports + market_pulse_reports
        )
    elif run_mode == "metaculus_cup":
        # The Metaculus Cup may be uninitialized near the start of a season
        # (Jan/May/Sep). MetaculusClient.ACX_2025_TOURNAMENT = 32564 and
        # MetaculusClient.AI_2027_TOURNAMENT_ID = "ai-2027" are also valid
        # targets here.
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                client.CURRENT_METACULUS_CUP_ID, return_exceptions=True
            )
        )
    elif run_mode == "test_questions":
        # The bot-testing-area tournament contains all question types and is
        # the recommended target for smoke-testing your bot.
        # https://www.metaculus.com/tournament/bot-testing-area/
        template_bot.skip_previously_forecasted_questions = False
        forecast_reports = asyncio.run(
            template_bot.forecast_on_tournament(
                "bot-testing-area", return_exceptions=True
            )
        )

    run_cost = run_cost_manager.current_usage
    run_cost_manager.__exit__(None, None, None)
    if publish_to_metaculus:
        month_total = add_spend(run_cost)
        logger.info(
            f"Run cost ${run_cost:.4f}; month total now ${month_total:.4f} "
            f"of cap ${MONTHLY_COST_CAP_USD:.2f}"
        )
    forecast_reports = drop_closed_question_errors(forecast_reports)
    template_bot.log_report_summary(forecast_reports)
    print_run_summary_banner(
        forecast_reports,
        will_publish=publish_to_metaculus,
        tournament_url=TOURNAMENT_URLS.get(run_mode),
    )
