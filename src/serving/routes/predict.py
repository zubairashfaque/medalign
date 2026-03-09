"""POST /predict endpoint for medical QA inference."""

from fastapi import APIRouter, HTTPException
from loguru import logger

from src.serving.schemas import PredictRequest, PredictResponse, Source

router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest) -> PredictResponse:
    """Generate a medical QA response.

    Args:
        request: PredictRequest with question and options.

    Returns:
        PredictResponse with answer, sources, and confidence.
    """
    from src.serving.app import get_model_state

    state = get_model_state()
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        if request.use_rag and state.rag_pipeline is not None:
            result = state.rag_pipeline.query(request.question, temperature=request.temperature)
            sources = [Source(**s) for s in result.get("sources", [])]
            return PredictResponse(
                answer=result["answer"],
                sources=sources,
                confidence=result.get("confidence", 0.0),
                model="medalign",
                use_rag=True,
            )
        else:
            # Direct generation without RAG
            from src.data.tokenizers import format_chatml_inference

            prompt = format_chatml_inference(request.question)
            inputs = state.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(state.model.device) for k, v in inputs.items()}

            output = state.model.generate(
                **inputs,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                do_sample=request.temperature > 0,
            )
            answer = state.tokenizer.decode(
                output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )

            return PredictResponse(
                answer=answer,
                sources=[],
                confidence=0.0,
                model="medalign",
                use_rag=False,
            )

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))
