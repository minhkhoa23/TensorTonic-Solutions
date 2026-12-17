# Histogram

A **histogram** groups observations by value. For a batch of predicted class IDs, the count for a class tells you how often the model chose it. The counts always add up to the batch size.

## Why counts can disappear

Two threads can read a count of 7 at the same time. If both write back 8, one observation disappears. An atomic increment makes each update take effect as a single operation, so the two increments leave the count at 9.

## When the distribution matters

A hundred updates spread over a hundred bins can proceed with little contention. A hundred updates to the same bin compete for one location. Local counters reduce the number of threads that compete at once, at the cost of extra storage and a later merge.