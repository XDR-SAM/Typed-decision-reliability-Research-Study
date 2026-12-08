"""Resource interruption evidence must not depend on unfinished Kaggle outputs."""
import time


def classify(record,text,remaining_hours=None,quota_fresh=False,now=None,stage=None):
    lower=text.lower();now=time.time() if now is None else now
    known_resource=any(x in lower for x in ['quota exhausted','exceeded the allotted runtime',
                      'maximum allowed execution time','session timed out','out of gpu quota'])
    window=record.get('job',{}).get('window_hours',3.0)
    issued_timeout_reached=now-record['submitted_at']>=window*3600-60
    exhausted=quota_fresh and remaining_hours is not None and remaining_hours<.5
    unexplained_cancel=('CANCEL_ACKNOWLEDGED' in record.get('status_output','').upper() and not known_resource and not exhausted)
    scientific=any(x in lower for x in ['nonfinite','checksum mismatch','sha256 mismatch','identity changed',
                  'exactly two tesla','encoder initialization differs','cuda out of memory','frozen file changed',
                  'label order mismatch','different frozen experiment','incomplete resume checkpoint'])
    if stage is not None and stage not in ['training_segment','external_checkpoint_verification','domain_complete_inference']:
        scientific=True
    eligible=(known_resource or issued_timeout_reached or exhausted) and not scientific and not unexplained_cancel
    return eligible,{'explicit_resource_log':known_resource,'issued_timeout_reached':issued_timeout_reached,
                     'fresh_quota_exhausted':exhausted,'scientific_or_integrity_gate_failed':scientific,
                     'unexplained_cancellation':unexplained_cancel,
                     'output_available':bool(text),'failure_stage':stage}
