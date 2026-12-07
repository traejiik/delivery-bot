using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

// STAGE A: drive to a single target pad in an empty arena.
//
// How ML-Agents uses this class (the RL loop):
//   OnEpisodeBegin       -> reset the world (start of an episode)
//   CollectObservations  -> the "state" the neural network sees
//   OnActionReceived     -> apply the network's action, hand out rewards
//   EndEpisode()         -> episode over, go back to OnEpisodeBegin
// The trainer (PPO in Python) adjusts the network so actions that lead
// to more total reward become more likely.
public class DeliveryAgent : Agent
{
    [Header("Scene references (drag these in)")]
    [SerializeField] Transform target;        // the PickupPad

    [Header("Movement")]
    [SerializeField] float moveForce = 15f;   // acceleration from full throttle
    [SerializeField] float turnSpeed = 180f;  // degrees per second at full steer
    [SerializeField] float maxSpeed = 6f;     // speed cap (also used to normalise observations)
    [SerializeField] float brakeStrength = 4f;
    [SerializeField] float lateralGrip = 8f;  // "tyre grip": how fast sideways sliding is cancelled

    [Header("Arena")]
    [SerializeField] float spawnRange = 8f;   // random positions are picked in -8..8 (arena is 20x20)
    [SerializeField] float minSpawnDistance = 4f;

    [Header("Rewards")]
    [SerializeField] float reachReward = 1f;
    [SerializeField] float wallPenalty = -0.05f;
    [SerializeField] float shapingScale = 0.1f;

    Rigidbody rb;
    float arenaDiagonal;   // longest possible distance, used to scale distances to 0..1
    float previousDistance;

    // Called once when the agent is created (like Start).
    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
        arenaDiagonal = Mathf.Sqrt(2f) * 20f;
    }

    // Called at the start of every episode: put everything in a fresh random state.
    public override void OnEpisodeBegin()
    {
        // Stop all movement left over from the previous episode.
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;

        // Random start position and heading for the agent.
        // localPosition = position relative to the Arena, so every arena copy works on its own.
        transform.localPosition = new Vector3(RandomCoord(), 0.5f, RandomCoord());
        transform.localRotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);

        // Random target position, not too close to the agent.
        Vector3 targetPos;
        int tries = 0;
        do
        {
            targetPos = new Vector3(RandomCoord(), target.localPosition.y, RandomCoord());
            tries++;
        } while (Vector3.Distance(Flat(targetPos), Flat(transform.localPosition)) < minSpawnDistance && tries < 20);
        target.localPosition = targetPos;

        previousDistance = DistanceToTarget();
    }

    // What the agent "sees" each decision. Space Size in Behavior Parameters must equal the count (5).
    // Everything is relative to the agent ("in front of me / to my left"), not world coordinates,
    // which makes the skill transfer to any position, heading or arena copy.
    public override void CollectObservations(VectorSensor sensor)
    {
        // 1-2: my velocity in my own frame (x = sideways, z = forwards), scaled to about -1..1
        Vector3 localVelocity = transform.InverseTransformDirection(rb.linearVelocity);
        sensor.AddObservation(localVelocity.x / maxSpeed);
        sensor.AddObservation(localVelocity.z / maxSpeed);

        // 3-4: direction to the target in my own frame (unit vector, so already -1..1)
        Vector3 toTarget = target.position - transform.position;
        toTarget.y = 0f;
        Vector3 localDirection = transform.InverseTransformDirection(toTarget.normalized);
        sensor.AddObservation(localDirection.x);
        sensor.AddObservation(localDirection.z);

        // 5: how far away the target is, scaled to 0..1
        sensor.AddObservation(DistanceToTarget() / arenaDiagonal);
    }

    // Called every physics step with the network's (or your keyboard's) action.
    // Continuous actions are floats in -1..1.
    public override void OnActionReceived(ActionBuffers actions)
    {
        var a = actions.ContinuousActions;
        float throttle = Mathf.Clamp(a[0], -1f, 1f);           // -1 reverse .. +1 forward
        float steer = Mathf.Clamp(a[1], -1f, 1f);              // -1 left .. +1 right
        float brake = (Mathf.Clamp(a[2], -1f, 1f) + 1f) / 2f;  // mapped to 0 (off) .. 1 (full)

        float dt = Time.fixedDeltaTime;

        // Steering: rotate around the vertical axis.
        rb.MoveRotation(rb.rotation * Quaternion.Euler(0f, steer * turnSpeed * dt, 0f));

        // Throttle: push along the direction the nose points.
        rb.AddForce(transform.forward * throttle * moveForce, ForceMode.Acceleration);

        // Grip + brake + speed cap, done in the agent's own frame.
        Vector3 v = transform.InverseTransformDirection(rb.linearVelocity);
        v.x = Mathf.Lerp(v.x, 0f, lateralGrip * dt);            // kill sideways sliding
        float slow = Mathf.Clamp01(1f - brake * brakeStrength * dt);
        v.x *= slow;
        v.z *= slow;
        Vector3 worldV = transform.TransformDirection(v);
        Vector3 flatV = new Vector3(worldV.x, 0f, worldV.z);
        if (flatV.magnitude > maxSpeed) flatV = flatV.normalized * maxSpeed;
        rb.linearVelocity = new Vector3(flatV.x, rb.linearVelocity.y, flatV.z);

        // Small time penalty every step -> "finish quickly". Adds up to -1 at timeout.
        if (MaxStep > 0) AddReward(-1f / MaxStep);

        // Progress shaping: tiny reward for getting closer, tiny penalty for moving away.
        float distance = DistanceToTarget();
        AddReward(shapingScale * (previousDistance - distance) / arenaDiagonal);
        previousDistance = distance;

        // Safety net: fell out of the arena.
        if (transform.localPosition.y < -1f)
        {
            AddReward(-1f);
            EndEpisode();
        }
    }

    // Manual control for testing (Behavior Type = Heuristic Only).
    // W/S = throttle, A/D = steer, Space = brake.
    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.ContinuousActions;
        a[0] = Input.GetAxis("Vertical");
        a[1] = Input.GetAxis("Horizontal");
        a[2] = Input.GetKey(KeyCode.Space) ? 1f : -1f;
    }

    // Reached the target pad (it is a trigger collider tagged "Pickup").
    void OnTriggerEnter(Collider other)
    {
        if (other.CompareTag("Pickup"))
        {
            AddReward(reachReward);
            EndEpisode();
        }
    }

    // Hit a wall: small penalty, once per bump (not every frame like OnCollisionStay).
    void OnCollisionEnter(Collision collision)
    {
        if (collision.collider.CompareTag("Walls"))
        {
            AddReward(wallPenalty);
        }
    }

    // ---- helpers ----
    float RandomCoord() => Random.Range(-spawnRange, spawnRange);

    static Vector3 Flat(Vector3 v) => new Vector3(v.x, 0f, v.z);

    float DistanceToTarget() => Vector3.Distance(Flat(transform.position), Flat(target.position));
}
