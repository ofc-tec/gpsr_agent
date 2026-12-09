COMMAND;

Tell me how many fruits are there on the storage rack


FEED BACK FOR GPSR The plan cannot reliably count fruits. detect_object does not provide a
supported aggregation mechanism for counting all detected instances.
Repeated calls for individual fruit classes are not sufficient.

The robot needs a capability that obtains all object detections,
filters them using the official GPSR category definitions,
and counts matching instances.

The final report must use the actual execution result rather
than an unsupported reference to detection results.