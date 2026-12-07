using UnityEngine;
using UnityEngine.Serialization;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

// STAGE C: drive to the pickup pad, collect the package, then deliver it to the drop-off pad,
// finding a way around two barriers. The RayPerceptionSensor3D component (added in the
// Inspector, not in code) lets the agent "see" walls and barriers.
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
    [FormerlySerializedAs("target")]          // keeps the PickupPad you already dragged in for stage A
    [SerializeField] Transform pickupPad;
    [SerializeField] Transform dropoffPad;
    [SerializeField] Transform package;       // the package cube (no collider)
    [SerializeField] Transform carryPoint;    // empty child of Agent where the package sits when carried

    [Header("Movement")]
    [SerializeField] float moveForce = 15f;   // acceleration from full throttle
    [SerializeField] float turnSpeed = 180f;  // degrees per second at full steer
    [SerializeField] float maxSpeed = 6f;     // speed cap (also used to normalise observations)
    [SerializeField] float brakeStrength = 4f;
    [SerializeField] float lateralGrip = 8f;  // "tyre grip": how fast sideways sliding is cancelled
    // Like a real car, reverse is weak and slow, so driving nose-first is always the faster way.
    // (With full-power reverse the agent learned to drive backwards: on a sphere both ways are equal.)
    [SerializeField] float reverseForceFactor = 0.4f; // reverse throttle = 40% of forward force
    [SerializeField] float maxReverseSpeed = 2f;

    [Header("Arena (local coordinates, arena is 20x20)")]
    [SerializeField] float spawnRange = 8f;           // agent spawns anywhere in -8..8
    [SerializeField] float minSpawnDistance = 4f;     // agent never spawns this close to a pad
    // Pickup zone = top-left quarter, drop-off zone = bottom-right quarter.
    // In stage C the barriers go between them, so the direct route is always blocked.
    [SerializeField] Vector2 pickupZoneX = new Vector2(-8f, -3f);
    [SerializeField] Vector2 pickupZoneZ = new Vector2(3f, 8f);
    [SerializeField] Vector2 dropoffZoneX = new Vector2(3f, 8f);
    [SerializeField] Vector2 dropoffZoneZ = new Vector2(-8f, -3f);

    [Header("Rewards")]
    [FormerlySerializedAs("reachReward")]
    [SerializeField] float pickupReward = 1f;
    [SerializeField] float deliveryReward = 2f;
    [SerializeField] float wallPenalty = -0.05f;
    [SerializeField] float shapingScale = 1f;

    Rigidbody rb;
    Transform arenaRoot;     // the Arena this agent belongs to (its parent)
    float arenaDiagonal;     // longest possible distance, used to scale distances to 0..1
    float previousDistance;

    // Episode state
    bool hasPackage;
    bool delivered;
    int collisions;
    int stepsToDeliver;
    bool episodeToReport;    // false before the very first episode

    // The current target: pickup pad until we carry the package, then the drop-off pad.
    Transform CurrentTarget => hasPackage ? dropoffPad : pickupPad;

    // Called once when the agent is created (like Start).
    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();
        arenaRoot = transform.parent;
        arenaDiagonal = Mathf.Sqrt(2f) * 20f;
    }

    // Called at the start of every episode: report the last episode, then reset everything.
    public override void OnEpisodeBegin()
    {
        ReportLastEpisode();

        // Reset episode state.
        hasPackage = false;
        delivered = false;
        collisions = 0;
        stepsToDeliver = 0;

        // Stop all movement left over from the previous episode.
        rb.linearVelocity = Vector3.zero;
        rb.angularVelocity = Vector3.zero;

        // Random pad positions inside their zones (localPosition = relative to the Arena).
        pickupPad.localPosition = new Vector3(
            Random.Range(pickupZoneX.x, pickupZoneX.y), pickupPad.localPosition.y,
            Random.Range(pickupZoneZ.x, pickupZoneZ.y));
        dropoffPad.localPosition = new Vector3(
            Random.Range(dropoffZoneX.x, dropoffZoneX.y), dropoffPad.localPosition.y,
            Random.Range(dropoffZoneZ.x, dropoffZoneZ.y));

        // Put the package back on the pickup pad.
        package.SetParent(arenaRoot, false);
        package.localPosition = pickupPad.localPosition + Vector3.up * 0.35f;
        package.localRotation = Quaternion.identity;

        // Random agent start, not on top of either pad (that would trigger them instantly).
        Vector3 start;
        int tries = 0;
        do
        {
            start = new Vector3(RandomCoord(), 0.5f, RandomCoord());
            tries++;
        } while ((FlatDistance(start, pickupPad.localPosition) < minSpawnDistance ||
                  FlatDistance(start, dropoffPad.localPosition) < minSpawnDistance ||
                  TouchesBarrier(start)) && tries < 50);
        transform.localPosition = start;
        transform.localRotation = Quaternion.Euler(0f, Random.Range(0f, 360f), 0f);

        previousDistance = DistanceToTarget();
    }

    // What the agent "sees" each decision. Space Size in Behavior Parameters must equal the count (7).
    // Everything is relative to the agent ("in front of me / to my left"), not world coordinates,
    // which makes the skill transfer to any position, heading or arena copy.
    public override void CollectObservations(VectorSensor sensor)
    {
        // 1-2: my velocity in my own frame (x = sideways, z = forwards), scaled to about -1..1
        Vector3 localVelocity = transform.InverseTransformDirection(rb.linearVelocity);
        sensor.AddObservation(localVelocity.x / maxSpeed);
        sensor.AddObservation(localVelocity.z / maxSpeed);

        // 3-4: direction to the CURRENT target in my own frame (unit vector, so already -1..1)
        Vector3 toTarget = CurrentTarget.position - transform.position;
        toTarget.y = 0f;
        Vector3 localDirection = transform.InverseTransformDirection(toTarget.normalized);
        sensor.AddObservation(localDirection.x);
        sensor.AddObservation(localDirection.z);

        // 5: how far away the current target is, scaled to 0..1
        sensor.AddObservation(DistanceToTarget() / arenaDiagonal);

        // 6: am I carrying the package? (tells the network which "phase" it is in)
        sensor.AddObservation(hasPackage ? 1f : 0f);

        // 7: current speed, scaled to 0..1
        sensor.AddObservation(new Vector3(rb.linearVelocity.x, 0f, rb.linearVelocity.z).magnitude / maxSpeed);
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
        // Reverse (throttle < 0) only gets a fraction of the force.
        float force = throttle >= 0f ? throttle * moveForce : throttle * moveForce * reverseForceFactor;
        rb.AddForce(transform.forward * force, ForceMode.Acceleration);

        // Grip + brake + speed cap, done in the agent's own frame.
        Vector3 v = transform.InverseTransformDirection(rb.linearVelocity);
        v.x = Mathf.Lerp(v.x, 0f, lateralGrip * dt);            // kill sideways sliding
        float slow = Mathf.Clamp01(1f - brake * brakeStrength * dt);
        v.x *= slow;
        v.z *= slow;
        v.z = Mathf.Max(v.z, -maxReverseSpeed);                // reverse speed cap
        Vector3 worldV = transform.TransformDirection(v);
        Vector3 flatV = new Vector3(worldV.x, 0f, worldV.z);
        if (flatV.magnitude > maxSpeed) flatV = flatV.normalized * maxSpeed;
        rb.linearVelocity = new Vector3(flatV.x, rb.linearVelocity.y, flatV.z);

        // Small time penalty every step -> "finish quickly". Adds up to -1 at timeout.
        if (MaxStep > 0) AddReward(-1f / MaxStep);

        // Progress shaping towards the current target.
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

    void OnTriggerEnter(Collider other)
    {
        // Pickup: only counts if we don't already have the package.
        if (!hasPackage && other.CompareTag("Pickup"))
        {
            hasPackage = true;
            AddReward(pickupReward);

            // Attach the package to the robot.
            package.SetParent(carryPoint, false);
            package.localPosition = Vector3.zero;
            package.localRotation = Quaternion.identity;

            // The target just changed, so restart the shaping from the new distance
            // (otherwise the jump in distance would look like a big penalty).
            previousDistance = DistanceToTarget();
        }
        // Delivery: only counts while carrying the package.
        else if (hasPackage && other.CompareTag("Dropoff"))
        {
            delivered = true;
            stepsToDeliver = StepCount;
            AddReward(deliveryReward);
            EndEpisode();
        }
    }

    // Hit a wall or barrier: small penalty, once per bump (not every frame like OnCollisionStay).
    void OnCollisionEnter(Collision collision)
    {
        if (collision.collider.CompareTag("Walls") || collision.collider.CompareTag("Barrier"))
        {
            collisions++;
            AddReward(wallPenalty);
        }
    }

    // Sends custom numbers to TensorBoard (they appear under "Delivery/...").
    // Called at the start of each episode for the one that just ended, so timeouts are counted too.
    void ReportLastEpisode()
    {
        if (episodeToReport)
        {
            var stats = Academy.Instance.StatsRecorder;
            stats.Add("Delivery/Success", delivered ? 1f : 0f);
            stats.Add("Delivery/PickedUp", hasPackage || delivered ? 1f : 0f);
            stats.Add("Delivery/Collisions", collisions);
            if (delivered) stats.Add("Delivery/StepsToDeliver", stepsToDeliver);
        }
        episodeToReport = true;
    }

    // ---- helpers ----
    float RandomCoord() => Random.Range(-spawnRange, spawnRange);

    // True if a spawn point (local to the arena) is within 1 unit of a barrier,
    // so the agent never starts inside or squashed against one.
    bool TouchesBarrier(Vector3 localPoint)
    {
        foreach (Collider c in Physics.OverlapSphere(arenaRoot.TransformPoint(localPoint), 1f))
            if (c.CompareTag("Barrier")) return true;
        return false;
    }

    static float FlatDistance(Vector3 a, Vector3 b) => Vector2.Distance(new Vector2(a.x, a.z), new Vector2(b.x, b.z));

    float DistanceToTarget() => FlatDistance(transform.position, CurrentTarget.position);
}
