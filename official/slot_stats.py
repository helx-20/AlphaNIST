"""Read-only snapshot of the official five-task monitor, single GPU."""
import torch


@torch.inference_mode()
def snapshot(reset):
    monitor = reset.success_monitor
    cells = reset.state_cell_indices.cpu()
    size = monitor.success_size.cpu()
    rates = monitor.get_success_rate().cpu().double()
    assert cells.shape == size.shape == rates.shape and cells.ndim == 1
    seen = size > 0
    assert ((cells[seen] >= 0) & (cells[seen] < 35)).all()
    rows = []
    for task in range(5):
        belongs = (cells >= 0) & (cells % 5 == task)
        measured = belongs & seen
        count = int(measured.sum())
        rows.append([int(belongs.sum()), count,
                     int((measured & (size == monitor.success_buf.shape[1])).sum()),
                     float(rates[measured].mean()) if count else None])
    return rows


def rj_coverage(cells, counts, family):
    """Per tag: available slots, completed on, succeeded on, top slot completions, successes."""
    cells, counts, family = cells.cpu(), counts.cpu(), family.cpu()
    rows = []
    for tag in range(7):
        done, won = counts[:, cells == 5 * tag + 4]
        if not (won <= done).all() or done.sum() != family[tag, 1] or won.sum() != family[tag, 2]:
            return None
        rows.append([done.numel(), int((done > 0).sum()), int((won > 0).sum()),
                     int(done.max()) if done.numel() else 0, int(won.max()) if won.numel() else 0])
    return rows
